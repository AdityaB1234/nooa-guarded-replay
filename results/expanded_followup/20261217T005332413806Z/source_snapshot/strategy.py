
import ast
import asyncio
from collections import deque
import copy
import hashlib
import json
from importlib.metadata import version
import inspect
from pathlib import Path
import sys
import threading
import time
import weakref

from nooa.strategies import CodeActStrategy, CompositeStrategy
from pydantic import TypeAdapter

from .program_cache import canonical, digest, guards_compatible, input_guard
from .format_executor import SAFE_BUILTINS
from .program_executor import execute_program
from .provenance import POLICY, analyze, contains_float

NUMERIC_GUIDANCE = ("\n\nNumerical precision for reusable programs: When the task requires exact integer results "
                    "from decimal-string inputs, use integer arithmetic or decimal.Decimal throughout the conversion "
                    "and accumulation. Do not convert those decimal strings through float or use floating-point scale "
                    "factors before int(). Use the current input parameters and submit return_result from Python. "
                    "Follow the task contract for other numerical semantics.\n")


def _stable(value):
    if isinstance(value, dict):
        return {str(key): _stable(item) for key, item in value.items()}
    if isinstance(value, (set, frozenset)):
        return sorted((_stable(item) for item in value), key=lambda item: json.dumps(item, sort_keys=True, default=str))
    if isinstance(value, (list, tuple)):
        return [_stable(item) for item in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return json.loads(json.dumps(value, default=str))


def implementation_identity():
    names = ("strategy.py", "program_cache.py", "program_executor.py", "provenance.py", "format_executor.py")
    return hashlib.sha256(b"".join(Path(__file__).with_name(name).read_bytes() for name in names)).hexdigest()


class GuardedReplayStrategy(CompositeStrategy):
    
    def __init__(self, cache, *, namespace, pure=False, fallback=None, required_inputs=None,
                 static_paths=(), validator=None, timeout=5.0, numeric_guidance=False):
        if pure is not True:
            raise ValueError("Replay requires an explicit pure=True task declaration")
        if not namespace or timeout <= 0:
            raise ValueError("Namespace and a positive timeout are required")
        self.cache, self.namespace = cache, namespace
        self.fallback = fallback or CodeActStrategy()
        if not isinstance(self.fallback, CodeActStrategy):
            raise TypeError("This adapter supports CodeActStrategy fallback only")
        self.required_inputs = None if required_inputs is None else tuple(required_inputs)
        self.static_paths = tuple(tuple(path) for path in static_paths)
        self.validator, self.timeout = validator, timeout
        self.numeric_guidance = bool(numeric_guidance)
        self.events = deque(maxlen=1000)
        self._locks = weakref.WeakValueDictionary()
        self._lock_guard = threading.Lock()
        self._implementation = implementation_identity()

    def get_block_overrides(self):
        return self.fallback.get_block_overrides()

    def get_block_order(self):
        return self.fallback.get_block_order()

    def get_static_block_keys(self):
        return self.fallback.get_static_block_keys()

    async def strategy_instructions(self, runtime):
        instructions = await self.fallback.strategy_instructions(runtime)
        return instructions + NUMERIC_GUIDANCE if self.numeric_guidance else instructions

    async def execution_context(self, runtime):
        return await self.fallback.execution_context(runtime)

    async def sandbox_context(self, runtime):
        return await self.fallback.sandbox_context(runtime)

    def _event(self, route, reason, key=None, **details):
        self.events.append({"time": time.time(), "route": route, "reason": reason, "key": key, **details})

    def _identity(self, runtime, call, guard):
        if version("nooa") != "0.0.12":
            raise ValueError("Unvalidated NOOA version")
        from nooa.runtime.actor import _current_llm_var
        llm = _current_llm_var.get()
        if llm is None or not getattr(llm, "model", None):
            raise ValueError("Cannot resolve active model identity")
        client_config = getattr(llm, "config", {})
        model_config = {key: client_config.get(key) for key in (
            "api_base", "base_url", "temperature", "top_p", "max_tokens", "seed") if key in client_config}
        config = self.fallback.config
        if config.preconditions or config.postconditions:
            raise ValueError("CodeAct conditions require normal execution")
        from nooa.strategies.prefill import InspectInputsPrefill
        if config.prefill is not None and type(config.prefill) is not InspectInputsPrefill:
            raise ValueError("Custom prefill requires normal execution")
        settings = _stable(config.model_dump(mode="python", exclude={"prefill", "preconditions", "postconditions"}))
        settings["prefill"] = "InspectInputsPrefill" if config.prefill is not None else None
        identity = digest({"namespace": self.namespace, "policy": POLICY, "implementation": self._implementation,
                       "python": list(sys.version_info[:3]), "nooa": version("nooa"),
                       "agent": f"{type(runtime.agent).__module__}.{type(runtime.agent).__qualname__}",
                       "agent_doc": type(runtime.agent).__doc__ or "", "method": call.method_name,
                       "signature": str(call.signature), "docstring": call.docstring or "",
                       "return_type": repr(call.return_type), "model": llm.model, "client_config": model_config,
                       "codeact": settings,
                       "required_inputs": sorted(self.required_inputs) if self.required_inputs is not None else None,
                       "validator": self.validator is not None, "numeric_guidance": self.numeric_guidance})
        return identity, f"{identity}:{digest(guard)}"

    def _shadowed_builtins(self, runtime, cells):
        used = {node.id for node in ast.walk(ast.parse("\n".join(cells)))
                if isinstance(node, ast.Name) and node.id in SAFE_BUILTINS}
        module = inspect.getmodule(type(runtime.agent))
        context = self.fallback._extract_module_context(module, agent=runtime.agent) if module else {}
        return sorted(name for name in used if name in context and context[name] is not SAFE_BUILTINS[name])

    def _admission(self, runtime, cells, arguments):
        try:
            decision = analyze(cells, list(arguments), self.required_inputs,
                               float_inputs=[name for name, value in arguments.items() if contains_float(value)],
                               record_inputs=[name for name, value in arguments.items() if type(value) is list])
            if decision["admitted"]:
                shadowed = self._shadowed_builtins(runtime, cells)
                if shadowed:
                    decision["admitted"] = False
                    decision["findings"].append({"kind": "shadowed_builtin", "names": shadowed})
            return decision
        except Exception as exc:
            return {"policy": POLICY, "admitted": False,
                    "findings": [{"kind": "admission_error", "error_type": type(exc).__name__}]}

    def _validate(self, arguments, actual, return_type):
        canonical(actual)
        validated = TypeAdapter(return_type).validate_python(actual, strict=True)
        if canonical(validated) != canonical(actual):
            raise ValueError("Return validation changed the value")
        if self.validator is not None and self.validator(copy.deepcopy(arguments), copy.deepcopy(actual)) is not True:
            raise ValueError("Task validator rejected replay")
        return actual

    async def _replay(self, cells, arguments):
        cancellation = threading.Event()
        worker = asyncio.create_task(asyncio.to_thread(execute_program, cells, copy.deepcopy(arguments),
                                                      timeout=self.timeout, cancellation=cancellation))
        try:
            return await asyncio.shield(worker)
        except asyncio.CancelledError:
            cancellation.set()
            await asyncio.shield(worker)
            raise

    async def _fallback(self, runtime, call):
        return await runtime.execute_nested(self.fallback, call)

    async def execute(self, runtime, call):
        try:
            if call.pre_ellipsis_code:
                raise ValueError("Methods with Python preambles are not cached")
            arguments = call.bound_parameters()
            canonical(arguments)
            arguments = copy.deepcopy(arguments)
            guard = input_guard(arguments, self.static_paths)
            identity, key = self._identity(runtime, call, guard)
        except Exception as exc:
            self._event("fallback", "unsupported_call", error_type=type(exc).__name__)
            return await self._fallback(runtime, call)
        lock_key = (id(asyncio.get_running_loop()), key)
        with self._lock_guard:
            lock = self._locks.get(lock_key)
            if lock is None:
                lock = asyncio.Lock()
                self._locks[lock_key] = lock
        async with lock:
            try:
                entry = self.cache.get(key)
                entries = [(key, entry)] if entry is not None else []
                if entry is None:
                    entries.extend((candidate_key, self.cache.get(candidate_key))
                                   for candidate_key in self.cache.keys_with_prefix(identity) if candidate_key != key)
            except Exception as exc:
                self._event("fallback", "cache_read_error", key, error_type=type(exc).__name__)
                return await self._fallback(runtime, call)
            miss_reason = "cache_miss"
            for candidate_key, entry in entries:
                if entry is None:
                    continue
                try:
                    admission = self._admission(runtime, entry["cells"], arguments)
                    if not admission["admitted"] or not guards_compatible(
                            entry["guard"], guard, allow_extra_fields=not admission["whole_record_use"]):
                        miss_reason = "guard_or_admission_miss"
                        continue
                    replay = await self._replay(entry["cells"], arguments)
                    if not replay["ok"]:
                        raise ValueError(replay["error_type"])
                    actual = self._validate(arguments, replay["actual"], call.return_type)
                    self._event("replay", "guarded_hit", candidate_key, replay_seconds=replay["seconds"])
                    return actual
                except Exception as exc:
                    miss_reason = "replay_rejected"
                    self._event("cache_rejected", miss_reason, candidate_key, error_type=type(exc).__name__)
            cells, failures = [], []

            async def capture(ctx, nxt):
                owner = ctx.runtime is runtime and asyncio.current_task() is task
                ctx = await nxt(ctx)
                if owner and not str(ctx.params.get("tool_call_id", "")).startswith("prefill_"):
                    cells.append(ctx.code)
                    if ctx.result is None or not ctx.result.success:
                        failures.append(True)
                return ctx

            task = asyncio.current_task()
            unsubscribe = runtime.event_manager.intercept("execute_python", capture)
            try:
                actual = await self._fallback(runtime, call)
            except BaseException:
                self._event("fallback", "fallback_failed", key)
                raise
            finally:
                unsubscribe()
            decision = self._admission(runtime, cells, arguments)
            if failures or not decision["admitted"]:
                self._event("fallback", miss_reason, key, stored=False, admission=decision,
                            admission_reason="failed_cell" if failures else "lineage_rejected")
                return actual
            if not getattr(self.cache, "accepts_writes", True):
                self._event("fallback", miss_reason, key, stored=False, admission=decision,
                            admission_reason="cache_read_only")
                return actual
            try:
                self._validate(arguments, actual, call.return_type)
                replay = await self._replay(cells, arguments)
                if not replay["ok"]:
                    raise ValueError(replay["error_type"])
                self._validate(arguments, replay["actual"], call.return_type)
                if canonical(actual) != canonical(replay["actual"]):
                    raise ValueError("Candidate differs from the completed NOOA result")
                self.cache.put(key, cells=cells, guard=guard, admission=decision)
                self._event("fallback", miss_reason, key, stored=True, admission=decision)
            except Exception as exc:
                self._event("fallback", miss_reason, key, stored=False, admission_reason="candidate_validation_failed",
                            error_type=type(exc).__name__)
            return actual
