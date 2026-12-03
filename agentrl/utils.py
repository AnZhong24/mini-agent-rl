"""Profiling, run metadata, checkpointing, deterministic prompt sampling."""
import json
import os
import platform
import random
import subprocess
import time
from contextlib import contextmanager


class PhaseTimer:
    """Accumulates wall time per named phase; syncs CUDA so GPU work is attributed correctly."""

    def __init__(self):
        self.t: dict[str, float] = {}

    @contextmanager
    def __call__(self, name: str):
        _cuda_sync()
        t0 = time.perf_counter()
        try:
            yield
        finally:
            _cuda_sync()
            self.t[name] = self.t.get(name, 0.0) + time.perf_counter() - t0

    def reset(self) -> dict:
        out, self.t = self.t, {}
        return out


def _cuda_sync():
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.synchronize()
    except ImportError:
        pass


def git_commit() -> str:
    try:
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        sha = subprocess.check_output(["git", "-C", root, "rev-parse", "--short", "HEAD"], text=True).strip()
        dirty = subprocess.check_output(["git", "-C", root, "status", "--porcelain", "--untracked-files=no"], text=True).strip()
        return sha + ("-dirty" if dirty else "")
    except Exception:
        return "unknown"


def env_info() -> dict:
    info = {"python": platform.python_version(), "host": platform.node(),
            "slurm_job_id": os.environ.get("SLURM_JOB_ID")}
    try:
        import torch
        import transformers
        import vllm
        info.update(torch=torch.__version__, vllm=vllm.__version__, transformers=transformers.__version__,
                    gpus=[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])
    except Exception as e:
        info["env_error"] = repr(e)
    return info


def write_json(path: str, obj) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)
    os.replace(tmp, path)


def append_jsonl(path: str, obj) -> None:
    with open(path, "a") as f:
        f.write(json.dumps(obj, ensure_ascii=False) + "\n")


class PromptSampler:
    """Deterministic epoch-shuffled batches: batch(step) depends only on (seed, step),
    so a resumed run sees exactly the prompts the original run would have seen."""

    def __init__(self, n: int, batch_size: int, seed: int):
        self.n, self.bs, self.seed = n, batch_size, seed

    def batch(self, step: int) -> list[int]:
        per_epoch = self.n // self.bs
        epoch, k = divmod(step, per_epoch)
        perm = list(range(self.n))
        random.Random(self.seed * 7919 + epoch).shuffle(perm)
        return perm[k * self.bs:(k + 1) * self.bs]


def _to_cpu(obj):
    import torch
    if isinstance(obj, torch.Tensor):
        return obj.detach().to("cpu", copy=True)
    if isinstance(obj, dict):
        return {k: _to_cpu(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return type(obj)(_to_cpu(v) for v in obj)
    return obj


class AsyncCheckpointer:
    """Snapshot GPU state to CPU (blocking, seconds), then write to disk in a
    background thread (minutes on NFS) while training continues.

    Only one write is in flight; a new save waits for the previous one first.
    The file is written to *.tmp and atomically renamed, so a crash never
    leaves a half-written "latest" checkpoint.
    """

    def __init__(self):
        self._thread = None
        self.last_write_seconds = None

    def save(self, path: str, trainer_state: dict, step: int, extra: dict) -> float:
        import threading
        import torch
        self.wait()
        t0 = time.perf_counter()
        payload = {"trainer": _to_cpu(trainer_state), "step": step, "extra": extra,
                   "torch_rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state_all(),
                   "py_rng": random.getstate()}
        blocking = time.perf_counter() - t0

        def write():
            t1 = time.perf_counter()
            tmp = path + ".tmp"
            torch.save(payload, tmp)
            os.replace(tmp, path)
            self.last_write_seconds = time.perf_counter() - t1
            print(f"checkpoint step {step} written in background ({self.last_write_seconds:.1f}s)", flush=True)

        self._thread = threading.Thread(target=write, daemon=False)
        self._thread.start()
        return blocking

    def wait(self) -> None:
        if self._thread is not None:
            self._thread.join()
            self._thread = None


def load_checkpoint(path: str) -> dict:
    import torch
    ck = torch.load(path, map_location="cpu", weights_only=False)
    torch.set_rng_state(ck["torch_rng"])
    torch.cuda.set_rng_state_all(ck["cuda_rng"])
    random.setstate(ck["py_rng"])
    return ck
