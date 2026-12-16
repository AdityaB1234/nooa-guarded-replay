import contextlib, copy, io, multiprocessing, time
from ..format_executor import SAFE_BUILTINS, _import, build_tree
def compile_cells(cells: list[str]):
    namespace = {"__builtins__": {**SAFE_BUILTINS, "__import__": _import}}
    tree = build_tree(cells)
    exec(compile(tree, "<captured-computational-cells>", "exec"), namespace)
    return namespace["cached_program"]


def _worker(cells, value, connection):
    result = {"actual": None, "error_type": None, "error_message": None,
              "execution_seconds": None, "stdout": "", "stderr": ""}
    stdout, stderr = io.StringIO(), io.StringIO()
    try:
        program = compile_cells(cells)
        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            start = time.perf_counter()
            try:
                actual = program(value)
            finally:
                result["execution_seconds"] = time.perf_counter() - start
        if type(actual) is int:
            result["actual"] = actual
        else:
            result["error_type"] = "ReturnTypeError"
            result["error_message"] = f"Expected int; received {type(actual).__name__}"
    except Exception as exc:
        result["error_type"], result["error_message"] = type(exc).__name__, str(exc)
    finally:
        result["stdout"], result["stderr"] = stdout.getvalue()[:20000], stderr.getvalue()[:20000]
        connection.send(result)
        connection.close()


def replay_cells(cells: list[str], value, timeout: float = 5.0) -> dict:
    context = multiprocessing.get_context("spawn")
    receiver, sender = context.Pipe(duplex=False)
    worker = context.Process(target=_worker, args=(cells, copy.deepcopy(value), sender))
    start = time.perf_counter()
    try:
        worker.start()
        sender.close()
        if receiver.poll(timeout):
            try:
                result = receiver.recv()
            except EOFError:
                result = {"actual": None, "error_type": "WorkerExited", "error_message": "No result"}
        else:
            result = {"actual": None, "error_type": "ReplayTimeout", "error_message": "Worker timeout"}
    finally:
        if worker.pid is not None:
            worker.join(timeout=0.1)
            if worker.is_alive():
                worker.terminate()
                worker.join(timeout=1)
            if worker.is_alive():
                worker.kill()
                worker.join()
        receiver.close()
        sender.close()
    result["end_to_end_seconds"] = time.perf_counter() - start
    return result
