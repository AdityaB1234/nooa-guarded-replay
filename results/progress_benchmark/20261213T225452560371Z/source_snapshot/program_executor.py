"""Isolated, timeout-bounded replay for named JSON inputs and outputs.

This reuses the study's syntax restrictions without changing its frozen source.
Process isolation and an allowlist are not a security boundary for hostile code.

v3: each replay runs `python -m nooa_guarded_replay.program_executor` as a fresh
subprocess, exchanging JSON over pipes. v2 used multiprocessing spawn, which
re-imported the caller's __main__ in every worker: slow when the caller imports
NOOA, and broken (re-running top-level code) in scripts without a main guard.
"""

import ast
import contextlib
import io
import json
import math
import os
from pathlib import Path
import subprocess
import sys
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


def _run(cells, arguments, cpu_seconds=4):
    result = {"ok": False, "actual": None, "error_type": None}
    stdout, stderr = LimitedOutput(), LimitedOutput()
    try:
        # A resource bound supplements the parent timeout on supported POSIX hosts.
        try:
            import resource
            # Derived from the caller's timeout (v2 hard-coded 4/5 s regardless of timeout).
            resource.setrlimit(resource.RLIMIT_CPU, (cpu_seconds, cpu_seconds + 1))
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
    return result


def _worker_main():
    payload = json.loads(sys.stdin.buffer.read())
    result = _run(payload["cells"], payload["arguments"], payload["cpu_seconds"])
    try:
        encoded = json.dumps(result)
    except (TypeError, ValueError) as exc:
        result.update(ok=False, actual=None, error_type="NonJSONResult", error_message=str(exc)[:1000])
        encoded = json.dumps(result)
    sys.__stdout__.write(encoded)
    sys.__stdout__.flush()


WORKER_CWD = Path(__file__).resolve().parents[1]  # directory containing the package


def execute_program(cells, arguments, *, timeout=5.0, cancellation=None):
    if timeout <= 0:
        raise ValueError("Timeout must be positive")
    canonical(arguments)
    payload = json.dumps({"cells": cells, "arguments": arguments,
                          "cpu_seconds": max(1, math.ceil(timeout))}).encode()
    start = time.perf_counter()
    # cwd puts this package first on sys.path for -m, whether or not it is installed.
    process = subprocess.Popen([sys.executable, "-B", "-m", "nooa_guarded_replay.program_executor"],
                               stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                               cwd=WORKER_CWD)
    output, status, first = None, None, True
    try:
        deadline = start + timeout
        while True:
            if cancellation is not None and cancellation.is_set():
                status = "ReplayCancelled"
                break
            remaining = deadline - time.perf_counter()
            if remaining <= 0:
                status = "ReplayTimeout"
                break
            try:
                output, _ = process.communicate(payload if first else None, timeout=min(0.02, remaining))
                break
            except subprocess.TimeoutExpired:
                first = False
    finally:
        if process.poll() is None:
            process.kill()
            try:
                process.communicate(timeout=2)
            except subprocess.TimeoutExpired:
                process.wait()
        for stream in (process.stdin, process.stdout):
            if stream is not None and not stream.closed:
                stream.close()
    if status is not None:
        result = {"ok": False, "actual": None, "error_type": status}
    else:
        try:
            result = json.loads(output) if process.returncode == 0 else None
        except ValueError:
            result = None
        if not isinstance(result, dict):
            result = {"ok": False, "actual": None, "error_type": "WorkerExited"}
    result["seconds"] = time.perf_counter() - start
    result["worker_pid"] = process.pid
    return result


if __name__ == "__main__":
    _worker_main()
