"""Minimal Python tool sandbox: run model-written code in a subprocess.

Isolation is intentionally light (separate process, timeout, memory/CPU rlimits,
temp cwd, isolated interpreter). Good enough for arithmetic; NOT a security
boundary for untrusted workloads (use containers / gVisor / firecracker there).
"""

import ast
import resource
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass


@dataclass
class ToolResult:
    output: str
    ok: bool
    seconds: float


def _limits(mem_mb: int, cpu_s: int):
    def apply():
        for lim, val in ((resource.RLIMIT_AS, mem_mb << 20), (resource.RLIMIT_CPU, cpu_s)):
            try:
                resource.setrlimit(lim, (val, val))
            except (ValueError, OSError):  # e.g. RLIMIT_AS is unsupported on macOS
                pass
    return apply


def auto_print_last_expr(code: str) -> str:
    """Like a notebook cell: if the last statement is a bare expression, print its value."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return code  # let the interpreter report the error
    if not tree.body or not isinstance(tree.body[-1], ast.Expr):
        return code
    last = tree.body[-1].value
    if isinstance(last, ast.Call) and isinstance(last.func, ast.Name) and last.func.id == "print":
        return code
    tree.body[-1] = ast.Expr(ast.Call(ast.Name("print", ast.Load()), [last], []))
    return ast.unparse(ast.fix_missing_locations(tree))


def run_python(code: str, timeout: float = 5.0, max_output_chars: int = 512, mem_mb: int = 1024) -> ToolResult:
    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory() as cwd:
        try:
            proc = subprocess.run(
                [sys.executable, "-I", "-c", auto_print_last_expr(code)],
                cwd=cwd, capture_output=True, text=True, timeout=timeout,
                preexec_fn=_limits(mem_mb, int(timeout) + 1), start_new_session=True,
                env={"PATH": "/usr/bin:/bin", "OMP_NUM_THREADS": "1"},
            )
            ok = proc.returncode == 0
            err_lines = proc.stderr.strip().splitlines()
            out = proc.stdout if ok else proc.stdout + (err_lines[-1] if err_lines else "error")
            if ok and not out.strip():
                out = "(no output; use print() to see values)"
        except subprocess.TimeoutExpired:
            ok, out = False, f"TimeoutError: execution exceeded {timeout}s"
    if len(out) > max_output_chars:
        out = out[:max_output_chars] + "...(truncated)"
    return ToolResult(out.strip(), ok, time.perf_counter() - t0)


class ToolExecutor:
    """Runs tool calls sequentially, in a thread pool, or in a process pool.

    backend="thread":  each call is its own subprocess, so threads already run in
                       parallel -- but the threads that babysit those subprocesses
                       (pipes, waits) live in *our* process and contend for the GIL.
    backend="process": the babysitting happens in separate worker processes; the
                       main process (which also drives the in-process vLLM engine)
                       only receives results. Workers are spawned, not forked, so
                       they never inherit CUDA state.
    """

    def __init__(self, parallel: bool = True, max_workers: int = 32, timeout: float = 5.0,
                 backend: str = "thread"):
        self.parallel, self.timeout, self.backend = parallel, timeout, backend
        if not parallel:
            self.pool = None
        elif backend == "process":
            import multiprocessing as mp
            from concurrent.futures import ProcessPoolExecutor
            self.pool = ProcessPoolExecutor(max_workers=max_workers, mp_context=mp.get_context("spawn"))
        else:
            self.pool = ThreadPoolExecutor(max_workers=max_workers)

    def run_batch(self, codes: list[str]) -> list[ToolResult]:
        if self.pool is None:
            return [run_python(c, self.timeout) for c in codes]
        return list(self.pool.map(run_python, codes, [self.timeout] * len(codes)))
