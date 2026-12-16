import functools
import hashlib
import os
import pickle
import time
from pathlib import Path

CACHE_DIR = Path(__file__).resolve().parent.parent / "cache"


def _cache_path(key: str) -> Path:
    CACHE_DIR.mkdir(exist_ok=True)
    digest = hashlib.sha256(key.encode()).hexdigest()[:16]
    return CACHE_DIR / f"{digest}.pkl"


def cached(ttl_seconds: int):
    def decorator(fn):
        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            key = f"{fn.__module__}.{fn.__name__}|{args}|{sorted(kwargs.items())}"
            path = _cache_path(key)

            if path.exists() and (time.time() - path.stat().st_mtime) < ttl_seconds:
                try:
                    with path.open("rb") as f:
                        return pickle.load(f)
                except (OSError, EOFError, pickle.UnpicklingError):
                    pass  # corrupt/partial cache file - just refetch

            result = fn(*args, **kwargs)
            # write to a temp file then swap it in, so a crash or a concurrent
            # Streamlit rerun never leaves a half-written pickle behind
            tmp = path.with_suffix(f".{os.getpid()}.tmp")
            with tmp.open("wb") as f:
                pickle.dump(result, f)
            os.replace(tmp, path)
            return result

        return wrapper
    return decorator