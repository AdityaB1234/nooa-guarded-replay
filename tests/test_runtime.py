
import asyncio
import json
from pathlib import Path
import random
import sqlite3
import sys
import tempfile
import types
import unittest
from unittest.mock import AsyncMock, patch

from nooa import Agent, strategy
from nooa.config import CodeActConfig
from nooa.strategies import CodeActStrategy
from nooa.unifiedllm import CompletionClient, LLMResponse
from nooa.llm_types import ToolCall

from nooa_guarded_replay.legacy.input_lineage_v2 import analyze as analyze_v2
from nooa_guarded_replay.legacy.input_lineage_v3 import analyze as analyze_v3
from nooa_guarded_replay.format_executor import terminal_print_source
from nooa_guarded_replay.provenance import analyze
from nooa_guarded_replay.program_cache import (ProgramCache, canonical, digest, guard_key,
                                                guards_compatible, input_guard)
from nooa_guarded_replay.program_executor import execute_program
from nooa_guarded_replay.strategy import GuardedReplayStrategy


class CacheKeyStabilityTests(unittest.TestCase):
    def test_codeact_settings_part_of_key_is_stable_across_hash_seeds(self):
        import os, subprocess
        code = ("import json\nfrom nooa.config import CodeActConfig\nfrom nooa_guarded_replay.strategy import _stable\n"
                "c=CodeActConfig(max_iterations=4)\n"
                "print(json.dumps(_stable(c.model_dump(mode='python',exclude={'prefill','preconditions','postconditions'})),sort_keys=True))")
        outputs = {subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True,
                                  env={**os.environ, "PYTHONHASHSEED": seed}).stdout for seed in ("1", "2", "3")}
        self.assertEqual(len(outputs), 1)


class LineageTests(unittest.TestCase):
    def check(self, code, expected, arguments=("value",), **kwargs):
        result = analyze([code], list(arguments), **kwargs)
        self.assertEqual(result["admitted"], expected, result)

    def test_alias_chains_preserve_current_inputs(self):
        self.check("a=value\nb=a\nvalue='old'\nreturn_result(len(b))", True)

    def test_literal_alias_overwrite_is_rejected(self):
        self.check("a='old'\nb=a\nvalue=b\nreturn_result(len(value))", False)

    def test_hardcoded_answer_and_dead_input_read_are_rejected(self):
        for code in ("return_result(2000)", "n=len(value)\nreturn_result(2000)"):
            with self.subTest(code=code):
                self.check(code, False)

    def test_terminal_print_extraction_requires_lineage(self):
        good = analyze(["result = len(value)\nprint(f'Result: {result}')"], ["value"])
        bad = analyze(["value = 'fixed'\nresult = len(value)\nprint(result)"], ["value"])
        self.assertTrue(good["admitted"], good)
        self.assertEqual(good["extraction"], "terminal_print")
        self.assertFalse(bad["admitted"])

    def test_terminal_print_extraction_rejects_ambiguity(self):
        result = analyze(["a = len(value)\nb = len(value)\nprint(a, b)"], ["value"])
        self.assertFalse(result["admitted"])

    def test_terminal_print_candidate_reassignment_is_rejected(self):
        cells = ["result=len(value)\nprint(result)\nresult=result*2"]
        self.assertIsNone(terminal_print_source(cells)[1])

    def test_selected_record_fields_are_separate_from_whole_record_use(self):
        selected = analyze(["return_result(sum(r['n'] for r in value))"], ["value"])
        whole = analyze(["return_result(sum(len(r) for r in value))"], ["value"])
        self.assertFalse(selected["whole_record_use"])
        self.assertTrue(whole["whole_record_use"])

    def test_record_use_analysis_fails_closed_for_indirect_access(self):
        probes = (
            "return_result(sum(len(row) for row in value))",
            "rows=value\nreturn_result(sum(len(row) for row in rows))",
            "def size(row):\n return len(row)\nreturn_result(sum(size(row) for row in value))",
            "return_result(len(value[0]))",
        )
        for code in probes:
            with self.subTest(code=code):
                self.assertTrue(analyze([code], ["value"])["whole_record_use"])

    def test_other_record_container_uses_fail_closed(self):
        probes = (
            "def f(rows):\n return sum(len(r) for r in rows)\nreturn_result(f(value))",
            "return_result(sum(len(r) for r in value[:]))",
            "return_result(sum(len(r) for r in list(value)))",
            "return_result(sum(len(a)+len(b) for a,b in zip(value,value)))",
            "return_result(sum(len(value[i]) for i in range(len(value))))",
        )
        for code in probes:
            with self.subTest(code=code):
                self.assertTrue(analyze([code], ["value"])["whole_record_use"])

    def test_enumerate_record_access_is_flagged(self):
        result = analyze(["return_result(sum(len(row) for _, row in enumerate(value)))"], ["value"])
        self.assertTrue(result["whole_record_use"])

    def test_frozen_v3_analyzer_keeps_its_policy_identity(self):
        self.assertEqual(analyze_v3(["return_result(len(value))"], ["value"])["policy"], "input_lineage_v3")
        self.assertEqual(analyze(["return_result(len(value))"], ["value"])["policy"], "input_lineage_v4")
        print_result = analyze_v3(["result=len(value)\nprint(result)"], ["value"])
        self.assertFalse(print_result["admitted"])

    def test_helper_propagates_arguments(self):
        self.check("def size(x):\n return len(x)\nreturn_result(size(value))", True)

    def test_helper_cannot_hide_overwrite(self):
        self.check("def size(x):\n x='old'\n return len(x)\nreturn_result(size(value))", False)

    def test_helper_can_close_over_input(self):
        self.check("def size():\n return len(value)\nreturn_result(size())", True)

    def test_recursive_helpers_fail_closed(self):
        self.check("def f(x):\n return f(x)\nreturn_result(f(value))", False)

    def test_multiple_arguments_are_required_by_default(self):
        self.check("return_result(a+b)", True, ("a", "b"))
        self.check("return_result(a)", False, ("a", "b"))
        self.check("return_result(a)", True, ("a", "b"), required_inputs=("a",))

    def test_comprehensions_and_boolean_conditions(self):
        self.check("return_result(sum(x['n'] for x in value if x['paid']))", True)

    def test_loop_accumulator(self):
        self.check("total=0\nfor x in value:\n total+=int(x)\nreturn_result(total)", True)

    def test_container_mutation_preserves_aliases(self):
        self.check("items=[]\nother=items\nfor x in value:\n other.append(x)\nreturn_result(items)", True)

    def test_local_mapping_and_set_mutations_are_admitted(self):
        self.check("counts={}\nfor row in value:\n counts[row['kind']]=counts.get(row['kind'],0)+1\nreturn_result(counts.get('paid',0))", True)
        self.check("seen=set()\nfor item in value:\n seen.add(item)\nreturn_result(len(seen))", True)

    def test_nested_and_input_container_writes_are_rejected(self):
        for code in ("value[0]=1\nreturn_result(len(value))",
                     "d={}\nd['row']={}\nd['row']['x']=1\nreturn_result(len(value)+len(d))"):
            self.check(code, False)

    def test_mutation_of_input_and_alias_is_rejected(self):
        for code in ("value.append(1)\nreturn_result(len(value))",
                     "alias=value\nalias.extend([1])\nreturn_result(len(value))",
                     "def f(x):\n return x\nalias=f(value)\nalias.append(1)\nreturn_result(len(alias))",
                     "def f(x):\n x.append(1)\n return len(x)\nreturn_result(f(value))"):
            with self.subTest(code=code):
                self.check(code,False)

    def test_branches_have_control_dependence(self):
        self.check("if value:\n return_result(1)\nelse:\n return_result(0)", True)

    def test_a_constant_return_path_fails_closed(self):
        self.check("if len(value)>2:\n return_result(len(value))\nreturn_result(2000)", False)

    def test_unknown_operations_fail_closed(self):
        for code in ("return_result(self.tool(value))", "return_result(open(value).read())",
                     "import os\nreturn_result(os.system(value))", "while value:\n pass\nreturn_result(value)",
                     "return_result((lambda x:x)(value))", "value[0]=1\nreturn_result(value)"):
            with self.subTest(code=code):
                self.check(code, False)

    def test_multiple_cells(self):
        self.assertTrue(analyze(["n=len(value)", "return_result(n*10)"], ["value"])["admitted"])

    def test_imported_computational_functions(self):
        self.check("from decimal import Decimal\nreturn_result(int(Decimal(value)*100))", True)
        self.check("from re import search as find\nreturn_result(int(find(r'\\d+',value).group()))", True)

    def test_try_parser_and_raising_errors(self):
        self.check("import datetime\ndef parse(x):\n for fmt in ['%Y-%m-%d','%m/%d/%Y']:\n  try:\n   d=datetime.datetime.strptime(x,fmt)\n   return d.year*10000+d.month*100+d.day\n  except ValueError:\n   pass\n raise ValueError('unsupported')\nreturn_result(parse(value))", True)

    def test_constant_exception_return_is_conservative(self):
        self.check("try:\n return_result(int(value))\nexcept ValueError:\n return_result(2000)",False)

    def test_constant_assigned_in_exception_handler_is_rejected(self):
        code = "try:\n total=sum(r['amount'] for r in value if r['paid'])\nexcept KeyError:\n total=0\nreturn_result(total)"
        self.check(code, False)
        self.assertTrue(analyze_v2([code], ["value"])["admitted"])

    def test_constant_returned_by_helper_exception_handler_is_rejected(self):
        self.check("def f(x):\n try:\n  return int(x)*3\n except ValueError:\n  return 21\nreturn_result(f(value))", False)

    def test_fall_through_handler_keeping_a_constant_is_rejected(self):
        self.check("result=0\ntry:\n result=int(value)\nexcept ValueError:\n pass\nreturn_result(result)", False)
        self.check("out=[]\ntry:\n out.append(int(value))\nexcept ValueError:\n out.append(0)\nreturn_result(out[0])", False)
        self.check("cents=0\ntry:\n cents=int(value)*100\nexcept ValueError:\n raise ValueError('no total')\nreturn_result(cents)", True)
        self.check("def f(s):\n n=0\n try:\n  n=int(s)\n except ValueError:\n  return len(s)\n return n\nreturn_result(f(value))", True)
        self.check("result=None\ntry:\n result=int(value)\nexcept ValueError:\n pass\nreturn_result(result)", True)

    def test_input_derived_exception_handlers_are_still_admitted(self):
        self.check("try:\n n=int(value)\nexcept ValueError:\n n=len(value)\nreturn_result(n)", True)
        self.check("total=0\nfor x in value:\n try:\n  total+=int(x)\n except ValueError:\n  continue\nreturn_result(total)", True)

    def test_lone_surrogate_source_does_not_raise(self):
        result = analyze(["return_result(value)\nx='\ud800'"], ["value"])
        self.assertIn("admitted", result)

    def test_invalid_sources_and_requirements(self):
        for cells in ([], [None], ["if invalid"]):
            self.assertFalse(analyze(cells, ["value"])["admitted"])
        self.assertFalse(analyze(["return_result(value)"], ["value"], ("missing",))["admitted"])

    def test_known_semantic_limit_is_explicit(self):
        self.check("return_result(value*999)", True)
        self.check("d={'current':value,'stale':2000}\nreturn_result(d['stale'])", True)


class CacheTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.path = Path(self.temp.name)/"cache.sqlite"
        self.cache = ProgramCache(self.path, max_entries=2)
        self.payload = dict(cells=["return_result(value)"], guard={}, admission={"admitted": True})

    def tearDown(self):
        self.temp.cleanup()

    def test_persists_across_instances(self):
        self.cache.put("a", **self.payload)
        self.assertEqual(ProgramCache(self.path).get("a")["cells"], self.payload["cells"])

    def test_capacity_and_lru(self):
        self.cache.put("a", **self.payload)
        self.cache.put("b", **self.payload)
        self.cache.get("a")
        self.cache.put("c", **self.payload)
        self.assertIsNone(self.cache.get("b"))
        self.assertIsNotNone(self.cache.get("a"))

    def test_ttl_and_clock_rollback_fail_closed(self):
        with patch("nooa_guarded_replay.program_cache.time.time", return_value=100):
            self.cache.put("a", **self.payload)
        self.assertIsNone(self.cache.get("a"))
        self.cache.put("b", **self.payload)
        with patch("nooa_guarded_replay.program_cache.time.time", return_value=100):
            self.assertIsNone(self.cache.get("b"))

    def test_corrupted_payload_is_a_miss(self):
        self.cache.put("a", **self.payload)
        with sqlite3.connect(self.path) as db:
            db.execute("UPDATE programs SET payload='bad json'")
        self.assertIsNone(self.cache.get("a"))

    def test_closed_cache_is_explicit(self):
        self.cache.close()
        with self.assertRaises(RuntimeError):
            self.cache.get("a")

    def test_schema_separates_bool_int_keys_and_empty_lists(self):
        guards = [digest(input_guard({"value": value})) for value in (True, 1, [], [1], {"a":1}, {"b":1})]
        self.assertEqual(len(set(guards)), len(guards))

    def test_structural_guard_allows_new_values_and_lengths(self):
        self.assertEqual(input_guard({"value":[{"n":1}]}), input_guard({"value":[{"n":4},{"n":5}]}))

    def test_empty_list_guard_is_one_way(self):
        empty, populated = input_guard({"value": []}), input_guard({"value": [{"n": 1}]})
        self.assertNotEqual(guard_key(empty), guard_key(populated))
        self.assertTrue(guards_compatible(populated, empty))
        self.assertFalse(guards_compatible(empty, populated))

    def test_extra_record_fields_require_proven_field_only_use(self):
        original = input_guard({"value": [{"n": 1}]})
        extra = input_guard({"value": [{"n": 1, "tag": "x"}]})
        missing = input_guard({"value": [{"tag": "x"}]})
        changed_type = input_guard({"value": [{"n": "1", "tag": "x"}]})
        self.assertFalse(guards_compatible(original, extra))
        self.assertTrue(guards_compatible(original, extra, allow_extra_fields=True))
        self.assertFalse(guards_compatible(original, missing, allow_extra_fields=True))
        self.assertFalse(guards_compatible(original, changed_type, allow_extra_fields=True))

    def test_static_paths_guard_values_without_storing_them(self):
        a = input_guard({"options":{"mode":"special-private-mode"},"value":1}, (("options","mode"),))
        b = input_guard({"options":{"mode":"other"},"value":1}, (("options","mode"),))
        self.assertNotEqual(a,b)
        self.assertNotIn("special-private-mode", canonical(a))
        with self.assertRaises(KeyError):
            input_guard({"value":1}, (("missing",),))

    def test_invalid_json_inputs(self):
        cycle=[]
        cycle.append(cycle)
        for value in (float("nan"), float("inf"), {1:"x"}, (1,2), object(), cycle, "a"*1_000_001):
            with self.subTest(kind=type(value).__name__), self.assertRaises(ValueError):
                canonical(value)


class ExecutorTests(unittest.TestCase):
    def test_named_arguments_and_structured_outputs(self):
        result=execute_program(["return_result({'total':a+b,'items':[a,b]})"], {"a":2,"b":3})
        self.assertTrue(result["ok"],result)
        self.assertEqual(result["actual"],{"total":5,"items":[2,3]})

    def test_multiple_cells_and_local_helpers(self):
        result=execute_program(["def f(x):\n return x*10", "return_result(f(value))"], {"value":3})
        self.assertEqual(result["actual"],30,result)

    def test_runtime_failure_is_reported(self):
        result=execute_program(["return_result(1/value)"], {"value":0})
        self.assertEqual(result["error_type"],"ZeroDivisionError")

    def assert_reaped(self, pid):
        import os
        with self.assertRaises(ProcessLookupError):
            os.kill(pid, 0)

    def test_timeout_and_process_cleanup(self):
        result=execute_program(["return_result(sum(range(100000000000)))"], {"value":1}, timeout=0.6)
        self.assertEqual(result["error_type"],"ReplayTimeout")
        self.assert_reaped(result["worker_pid"])

    def test_cancellation_kills_the_worker(self):
        import threading
        cancellation=threading.Event()
        threading.Timer(0.3, cancellation.set).start()
        result=execute_program(["return_result(sum(range(100000000000)))"], {"value":1}, timeout=10, cancellation=cancellation)
        self.assertEqual(result["error_type"],"ReplayCancelled")
        self.assert_reaped(result["worker_pid"])

    def test_worker_does_not_reimport_the_callers_main_module(self):
        import subprocess, sys, textwrap
        with tempfile.TemporaryDirectory() as temp:
            marker=Path(temp)/"imports.log"
            script=Path(temp)/"caller.py"
            script.write_text(textwrap.dedent(f"""
                from pathlib import Path
                with open({str(marker)!r}, "a") as log:
                    log.write("x")
                from nooa_guarded_replay.program_executor import execute_program
                print(execute_program(["return_result(value*2)"], {{"value": 21}})["actual"])
            """))
            output=subprocess.run([sys.executable, str(script)], capture_output=True, text=True, timeout=60)
            self.assertEqual(output.stdout.strip(), "42", output.stderr)
            self.assertEqual(marker.read_text(), "x")

    def test_cpu_limit_follows_timeout(self):
        from nooa_guarded_replay.program_executor import _run
        for cpu_seconds in (4, 12):
            with self.subTest(cpu_seconds=cpu_seconds), patch("resource.setrlimit") as setrlimit:
                _run(["return_result(value)"], {"value": 1}, cpu_seconds)
                setrlimit.assert_called_once()
                self.assertEqual(setrlimit.call_args.args[1], (cpu_seconds, cpu_seconds + 1))

    def test_output_budget_is_bounded_during_execution(self):
        result=execute_program(["print('a'*100000)\nreturn_result(len(value))"], {"value":"abc"})
        self.assertTrue(result["ok"],result)
        self.assertEqual(len(result["stdout"]),20000)

    def test_non_json_and_oversized_results_fail(self):
        for code in ("return_result({1,2})", "return_result('x'*1000001)", "return_result(float('nan'))"):
            with self.subTest(code=code):
                self.assertFalse(execute_program([code], {"value":1})["ok"])

    def test_datetime_decimal_and_regex(self):
        cases=[("import datetime\nreturn_result(datetime.datetime.strptime(value,'%Y-%m-%d').year)","2028-02-29",2028),
               ("import decimal\nreturn_result(int(decimal.Decimal(value)*100))","12.34",1234),
               ("import re\nreturn_result(int(re.search(r'\\d+',value).group()))","abc42",42)]
        for code,value,expected in cases:
            with self.subTest(code=code):
                result=execute_program([code],{"value":value})
                self.assertEqual(result["actual"],expected,result)

    def test_seeded_supported_inputs_match_independent_reference(self):
        rng=random.Random(583)
        for _ in range(5):
            values=[{"n":rng.randrange(-100000,100000),"paid":bool(rng.randrange(2))} for _ in range(80)]
            expected=0
            for item in values:
                if item["paid"]:
                    expected+=item["n"]
            result=execute_program(["return_result(sum(x['n'] for x in value if x['paid']))"],{"value":values})
            self.assertEqual(result["actual"],expected,result)


def response(code, number=1):
    return LLMResponse(parts=(ToolCall(id=f"python-{number}", name="execute_python", arguments=json.dumps({"code":code})),),
                       finish_reason="tool_calls")


class IntegrationTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.cache=ProgramCache(Path(self.temp.name)/"cache.sqlite")
        self.replay=GuardedReplayStrategy(self.cache,namespace="offline-v1",pure=True,
            fallback=CodeActStrategy(config=CodeActConfig(max_iterations=3,max_retries=1,max_tokens=1000,temperature=0)))
        self.llm=CompletionClient("openai/offline-test",api_key="offline-not-a-real-key",api_base="http://127.0.0.1:9/v1")

    async def asyncTearDown(self):
        self.temp.cleanup()

    def agent(self, strategy_instance=None, return_type=int):
        selected=strategy_instance or self.replay
        class Calculation(Agent):
            """Perform pure computations from current arguments using Python."""
            @strategy(selected)
            async def calculate(self, value: int) -> return_type:
                """Return three times value, computed from the current input."""
                ...
        return Calculation(llm=self.llm)

    async def test_actual_nooa_cold_capture_then_warm_hit(self):
        with patch.object(self.llm,"acall",AsyncMock(return_value=response("return_result(value*3)"))) as api:
            self.assertEqual(await self.agent().calculate(7),21)
            self.assertTrue(self.replay.events[-1].get("stored"),list(self.replay.events))
            self.assertEqual(await self.agent().calculate(11),33)
            self.assertEqual(api.await_count,1)

    async def test_hardcoded_source_never_enters_cache(self):
        with patch.object(self.llm,"acall",AsyncMock(side_effect=lambda *a,**k: response("old=21\nreturn_result(old)"))) as api:
            await self.agent().calculate(7)
            await self.agent().calculate(7)
            self.assertEqual(api.await_count,2)
            self.assertTrue(all(not event.get("stored",False) for event in self.replay.events))

    async def test_builtin_shadowed_by_agent_module_never_enters_cache(self):
        module = types.ModuleType("shadowed_agent_module")
        module.abs = lambda x: x + 1
        sys.modules[module.__name__] = module
        self.addCleanup(sys.modules.pop, module.__name__, None)
        selected = self.replay
        class Shadowed(Agent):
            """Perform pure computations from current arguments using Python."""
            @strategy(selected)
            async def calculate(self, value: int) -> int:
                """Return abs(value), computed from the current input."""
                ...
        Shadowed.__module__ = module.__name__
        module.Shadowed = Shadowed
        with patch.object(self.llm,"acall",AsyncMock(side_effect=lambda *a,**k: response("return_result(abs(value))"))) as api:
            await Shadowed(llm=self.llm).calculate(-7)
            await Shadowed(llm=self.llm).calculate(-7)
            self.assertEqual(api.await_count,2)
            event=self.replay.events[-1]
            self.assertFalse(event.get("stored"), event)
            self.assertIn("shadowed_builtin",[f["kind"] for f in event["admission"]["findings"]])

    async def test_admission_error_falls_back_to_nooa_answer(self):
        with patch("nooa_guarded_replay.strategy.analyze", side_effect=UnicodeEncodeError("utf-8","x",0,1,"bad")), \
             patch.object(self.llm,"acall",AsyncMock(return_value=response("return_result(value*3)"))):
            self.assertEqual(await self.agent().calculate(7),21)
            self.assertFalse(self.replay.events[-1].get("stored"))
            self.assertEqual(self.replay.events[-1]["admission"]["findings"][0]["kind"],"admission_error")

    async def test_runtime_error_rejects_cached_source_and_falls_back(self):
        with patch.object(self.llm,"acall",AsyncMock(side_effect=[response("return_result(30//value)"),response("return_result(value*3)",2)])) as api:
            self.assertEqual(await self.agent().calculate(2),15)
            self.assertEqual(await self.agent().calculate(0),0)
            self.assertEqual(api.await_count,2)
            self.assertTrue(any(event["route"]=="cache_rejected" for event in self.replay.events))

    async def test_contract_validator_rejects_type_valid_wrong_replay(self):
        self.replay.validator=lambda arguments,output: output==arguments["value"]*3
        with patch.object(self.llm,"acall",AsyncMock(side_effect=[response("return_result(value*3 if value<10 else 999)"),response("return_result(value*3)",2)])) as api:
            self.assertEqual(await self.agent().calculate(7),21)
            self.assertEqual(await self.agent().calculate(11),33)
            self.assertEqual(api.await_count,2)

    async def test_plain_source_can_still_be_wrong_without_validator(self):
        with patch.object(self.llm,"acall",AsyncMock(return_value=response("return_result(value*999)"))) as api:
            self.assertEqual(await self.agent().calculate(7),6993)
            self.assertEqual(await self.agent().calculate(11),10989)
            self.assertEqual(api.await_count,1)

    async def test_cache_failure_does_not_break_nooa(self):
        self.cache.close()
        with patch.object(self.llm,"acall",AsyncMock(return_value=response("return_result(value*3)"))) as api:
            self.assertEqual(await self.agent().calculate(7),21)
            self.assertEqual(api.await_count,1)
            self.assertEqual(self.replay.events[-1]["reason"],"cache_read_error")

    async def test_namespace_change_invalidates_cache(self):
        with patch.object(self.llm,"acall",AsyncMock(side_effect=lambda *a,**k: response("return_result(value*3)"))) as api:
            await self.agent().calculate(7)
            second=GuardedReplayStrategy(self.cache,namespace="offline-v2",pure=True,fallback=self.replay.fallback)
            await self.agent(second).calculate(8)
            self.assertEqual(api.await_count,2)

    async def test_concurrent_cold_calls_generate_once(self):
        with patch.object(self.llm,"acall",AsyncMock(return_value=response("return_result(value*3)"))) as api:
            result=await asyncio.gather(*(self.agent().calculate(i) for i in range(1,6)))
            self.assertEqual(result,[3,6,9,12,15])
            self.assertEqual(api.await_count,1)

    async def test_fallback_exception_removes_capture_middleware(self):
        with patch.object(self.llm,"acall",AsyncMock(side_effect=RuntimeError("simulated API failure"))):
            with self.assertRaises(Exception):
                await self.agent().calculate(7)
        with patch.object(self.llm,"acall",AsyncMock(return_value=response("return_result(value*3)"))):
            self.assertEqual(await self.agent().calculate(8),24)
            self.assertTrue(self.replay.events[-1].get("stored"),list(self.replay.events))

    async def test_strict_bool_int_validation(self):
        with self.assertRaises(Exception):
            self.replay._validate({"value":1},True,int)

    async def test_cancelling_replay_cleans_up_process(self):
        import multiprocessing
        before={p.pid for p in multiprocessing.active_children()}
        task=asyncio.create_task(self.replay._replay(["return_result(sum(range(100000000000)))"],{"value":1}))
        await asyncio.sleep(0.08)
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        self.assertEqual({p.pid for p in multiprocessing.active_children()},before)

    async def test_multiple_arguments_defaults_and_keyword_only(self):
        selected=self.replay
        class Addition(Agent):
            @strategy(selected)
            async def add(self, a:int, b:int=2, *, scale:int=3)->dict[str,int]:
                """Return {'total': (a+b)*scale}, computed with Python from these inputs."""
                ...
        with patch.object(self.llm,"acall",AsyncMock(return_value=response("return_result({'total':(a+b)*scale})"))) as api:
            self.assertEqual(await Addition(llm=self.llm).add(1),{"total":9})
            self.assertTrue(self.replay.events[-1].get("stored"),list(self.replay.events))
            self.assertEqual(await Addition(llm=self.llm).add(a=4,b=5,scale=6),{"total":54})
            self.assertEqual(api.await_count,1)

    async def test_reused_agent_and_new_cache_instance(self):
        with patch.object(self.llm,"acall",AsyncMock(return_value=response("return_result(value*3)"))) as api:
            agent=self.agent()
            self.assertEqual(await agent.calculate(7),21)
            self.assertEqual(await agent.calculate(8),24)
            other=GuardedReplayStrategy(ProgramCache(self.cache.path),namespace="offline-v1",pure=True,fallback=self.replay.fallback)
            self.assertEqual(await self.agent(other).calculate(9),27)
            self.assertEqual(api.await_count,1)

    async def test_schema_change_generates_a_separate_entry(self):
        selected=self.replay
        class Size(Agent):
            @strategy(selected)
            async def size(self,value:list[int])->int:
                """Return the number of elements in value using Python."""
                ...
        with patch.object(self.llm,"acall",AsyncMock(side_effect=lambda *a,**k: response("return_result(len(value))"))) as api:
            self.assertEqual(await Size(llm=self.llm).size([]),0)
            self.assertEqual(await Size(llm=self.llm).size([1]),1)
            self.assertEqual(await Size(llm=self.llm).size([2,3]),2)
            self.assertEqual(api.await_count,2)

    async def test_extra_record_fields_replay_field_only_program(self):
        selected=self.replay
        class GroupCount(Agent):
            @strategy(selected)
            async def count(self,records:list[dict],group:str)->int:
                ...
        code="return_result(sum(1 for record in records if record.get('group') == group))"
        with patch.object(self.llm,"acall",AsyncMock(side_effect=lambda *a,**k: response(code))) as api:
            agent=GroupCount(llm=self.llm)
            self.assertEqual(await agent.count([{"group":"paid"}],"paid"),1)
            self.assertEqual(await agent.count([{"group":"paid","tag":"x"}],"paid"),1)
            self.assertEqual(api.await_count,1)

    async def test_extra_record_fields_fall_back_for_whole_record_use(self):
        selected=self.replay
        class GroupSize(Agent):
            @strategy(selected)
            async def count(self,records:list[dict],group:str)->int:
                ...
        code="return_result(sum(len(record) for record in records if record.get('group') == group))"
        with patch.object(self.llm,"acall",AsyncMock(side_effect=lambda *a,**k: response(code))) as api:
            agent=GroupSize(llm=self.llm)
            self.assertEqual(await agent.count([{"group":"paid"}],"paid"),1)
            self.assertEqual(await agent.count([{"group":"paid","tag":"x"}],"paid"),2)
            self.assertEqual(api.await_count,2)

    async def test_empty_list_capture_does_not_replay_on_populated_list(self):
        selected=self.replay
        class ListLength(Agent):
            @strategy(selected)
            async def calculate(self,value:list[int])->int:
                ...
        with patch.object(self.llm,"acall",AsyncMock(side_effect=lambda *a,**k: response("return_result(len(value))"))) as api:
            agent = ListLength(llm=self.llm)
            self.assertEqual(await agent.calculate([]),0)
            self.assertEqual(await agent.calculate([1]),1)
            self.assertEqual(await agent.calculate([]),0)
            self.assertEqual(api.await_count,2)
            self.assertEqual(sum(event["route"] == "fallback" for event in self.replay.events),2)

    async def test_populated_list_capture_replays_on_empty_list(self):
        selected=self.replay
        class ListLength(Agent):
            @strategy(selected)
            async def calculate(self,value:list[int])->int:
                ...
        with patch.object(self.llm,"acall",AsyncMock(return_value=response("return_result(len(value))"))) as api:
            agent=ListLength(llm=self.llm)
            self.assertEqual(await agent.calculate([1,2]),2)
            self.assertEqual(await agent.calculate([]),0)
            self.assertEqual(api.await_count,1)

    async def test_static_guard_change_generates_a_separate_entry(self):
        self.replay.static_paths=(("value",),)
        with patch.object(self.llm,"acall",AsyncMock(side_effect=lambda *a,**k: response("return_result(value*3)"))) as api:
            self.assertEqual(await self.agent().calculate(7),21)
            self.assertEqual(await self.agent().calculate(8),24)
            self.assertEqual(await self.agent().calculate(8),24)
            self.assertEqual(api.await_count,2)

    async def test_malformed_cached_source_is_reanalyzed(self):
        with patch.object(self.llm,"acall",AsyncMock(side_effect=lambda *a,**k: response("return_result(value*3)"))) as api:
            await self.agent().calculate(7)
            key=self.replay.events[-1]["key"]
            entry=self.cache.get(key)
            self.cache.put(key,cells=["return_result(2000)"],guard=entry["guard"],admission={"admitted":True})
            self.assertEqual(await self.agent().calculate(8),24)
            self.assertEqual(api.await_count,2)

    async def test_cancelling_fallback_does_not_leave_middleware(self):
        started=asyncio.Event()
        async def slow(*args,**kwargs):
            started.set()
            await asyncio.Event().wait()
        with patch.object(self.llm,"acall",AsyncMock(side_effect=slow)):
            agent=self.agent()
            task=asyncio.create_task(agent.calculate(7))
            await started.wait()
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task
        with patch.object(self.llm,"acall",AsyncMock(return_value=response("return_result(value*3)"))):
            self.assertEqual(await agent.calculate(8),24)
            self.assertTrue(self.replay.events[-1].get("stored"),list(self.replay.events))

    async def test_purity_opt_in_is_required(self):
        with self.assertRaisesRegex(ValueError,"pure=True"):
            GuardedReplayStrategy(self.cache,namespace="unsafe")


if __name__ == "__main__":
    unittest.main()
