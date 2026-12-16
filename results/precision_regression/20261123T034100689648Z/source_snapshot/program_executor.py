"""Isolated, timeout-bounded replay for named JSON inputs and outputs.

This reuses the study's syntax restrictions without changing its frozen source.
Process isolation and an allowlist are not a security boundary for hostile code.
"""

import ast
import contextlib
import io
import multiprocessing
import time

from .format_executor import SAFE_BUILTINS, _import, build_tree
from .program_cache import canonical


class LimitedOutput(io.StringIO):
    def write(self, value):
        available = max(0, 20_000 - self.tell())
        super().write(value[:available])
        return len(value)


def compile_program(cells, arguments):
    if any(not name.isidentifier() or name.startswith("__") for name in arguments):
        raise ValueError("Invalid argument name")
    tree = build_tree(cells)
    tree.body[0].args.args = [ast.arg(arg=name) for name in arguments]
    namespace = {"__builtins__": {**SAFE_BUILTINS, "__import__": _import}}
    exec(compile(ast.fix_missing_locations(tree), "<guarded-replay>", "exec"), namespace)
    return namespace["cached_program"]


def _worker(cells, arguments, sender):
    result = {"ok": False, "actual": None, "error_type": None}
    stdout, stderr = LimitedOutput(), LimitedOutput()
    try:
        # A resource bound supplements the parent timeout on supported POSIX hosts.
        try:
            import resource
            resource.setrlimit(resource.RLIMIT_CPU, (4, 5))
        except (ImportError, ValueError, OSError):
            pass
        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            result["actual"] = compile_program(cells, list(arguments))(**arguments)
            canonical(result["actual"])
        result["ok"] = True
    except BaseException as exc:
        result["actual"] = None
        result["error_type"] = type(exc).__name__
        result["error_message"] = str(exc)[:1000]
    finally:
        result["stdout"], result["stderr"] = stdout.getvalue(), stderr.getvalue()
        try:
            sender.send(result)
        finally:
            sender.close()


def execute_program(cells, arguments, *, timeout=5.0, cancellation=None):
    if timeout <= 0:
        raise ValueError("Timeout must be positive")
    canonical(arguments)
    context = multiprocessing.get_context("spawn")
    receiver, sender = context.Pipe(duplex=False)
    process = context.Process(target=_worker, args=(cells, arguments, sender))
    start = time.perf_counter()
    try:
        process.start()
        sender.close()
        deadline = start + timeout
        ready = False
        while time.perf_counter() < deadline and not (cancellation is not None and cancellation.is_set()):
            if receiver.poll(min(0.02, max(0, deadline - time.perf_counter()))):
                ready = True
                break
        if ready:
            try:
                result = receiver.recv()
            except (EOFError, OSError):
                result = {"ok": False, "actual": None, "error_type": "WorkerExited"}
        else:
            result = {"ok": False, "actual": None,
                      "error_type": "ReplayCancelled" if cancellation is not None and cancellation.is_set() else "ReplayTimeout"}
    finally:
        if process.pid is not None:
            process.join(timeout=0.05)
            if process.is_alive():
                process.terminate()
                process.join(timeout=0.5)
            if process.is_alive():
                process.kill()
                process.join()
        receiver.close()
        sender.close()
    result["seconds"] = time.perf_counter() - start
    return result
