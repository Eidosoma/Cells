"""Local workspace defaults with an explicit site scratch-root override."""

import os
from pathlib import Path


def output_root():
    root = Path(os.environ.get("CELLS_OUTPUT_ROOT", "/mnt/workspaces"))
    if not root.is_absolute() or root.resolve() == Path("/"):
        raise ValueError("CELLS_OUTPUT_ROOT must be an absolute dedicated output root")
    return root.resolve()


def within_output_root(path):
    path = Path(path).resolve()
    return output_root() in path.parents


def shared_compilation_cache():
    """Whether this process runs under the opt-in to this VM's shared CPU compilation cache
    (scripts/run_detached.sh --jax-cache, scripts/with_jax_cache.sh): its marker names the cache
    folder JAX was given, and JAX is held to the CPU. Nothing else counts as opting in."""
    folder = os.environ.get("CELLS_JAX_CACHE")
    return bool(folder) and (
        os.environ.get("JAX_COMPILATION_CACHE_DIR") == folder
        and os.environ.get("JAX_ENABLE_COMPILATION_CACHE") == "true"
        and os.environ.get("JAX_PLATFORMS") == "cpu"
        and not os.environ.get("CUDA_VISIBLE_DEVICES")
    )


def disable_compilation_cache():
    """JAX's persistent compilation cache off for this process and every process it starts."""
    os.environ["JAX_ENABLE_COMPILATION_CACHE"] = "false"
    os.environ.pop("JAX_COMPILATION_CACHE_DIR", None)


def configure_caches():
    """Scratch and cache folders under the output root, for an engine CLI and the processes it
    starts.

    JAX's persistent compilation cache is never turned on here (D321). This used to point
    JAX_COMPILATION_CACHE_DIR at a folder under the output root, which the ensemble's freshly spawned
    GPU workers inherited: the configuration of the 8 November L4 bitwise failure. The cache stays
    on only under the CPU-only opt-in (shared_compilation_cache); otherwise it is disabled, so no
    child picks one up from its parent. The ensemble's GPU workers disable it themselves too.
    """
    root = output_root() / "Cells"
    for name, relative in (
        ("TMPDIR", "tmp"),
        ("XDG_CACHE_HOME", "cache"),
        ("CUDA_CACHE_PATH", "cache/cuda"),
    ):
        chosen = Path(os.environ.get(name, str(root / relative))).resolve()
        if not within_output_root(chosen):
            chosen = root / relative
        chosen.mkdir(parents=True, exist_ok=True)
        os.environ[name] = str(chosen)
    if not shared_compilation_cache():
        disable_compilation_cache()
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
