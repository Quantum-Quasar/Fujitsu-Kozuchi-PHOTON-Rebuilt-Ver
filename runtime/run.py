"""Serve JSON Lines requests with the Shino Engine CUDA worker for Inkling."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading


ROOT = Path(__file__).resolve().parent
if str(ROOT.parent) not in sys.path:
    sys.path.insert(0, str(ROOT.parent))

_CACHE_LOCK = threading.Lock()
_RESOLVED_PATH_CACHE: dict[tuple[str, bool], str] = {}
_PROFILE_CACHE: dict[str, dict] = {}


def clear_path_cache() -> None:
    """Clear cached resolved binary paths and parsed runtime profiles."""
    with _CACHE_LOCK:
        _RESOLVED_PATH_CACHE.clear()
        _PROFILE_CACHE.clear()


def resolve_binary_path(path: Path | str, *, strict: bool = True, refresh: bool = False) -> str:
    """Resolve and cache a binary/library filesystem path to avoid redundant stat/realpath calls."""
    key = (str(path), strict)
    if not refresh:
        with _CACHE_LOCK:
            cached = _RESOLVED_PATH_CACHE.get(key)
            if cached is not None:
                return cached
    resolved = str(Path(path).resolve(strict=strict))
    with _CACHE_LOCK:
        _RESOLVED_PATH_CACHE[key] = resolved
    return resolved


def load_profile(profile_path: Path | None = None, *, refresh: bool = False) -> dict:
    """Load and cache the static Inkling runtime profile JSON."""
    target = str((profile_path or (ROOT / "inkling-profile.json")).resolve())
    if not refresh:
        with _CACHE_LOCK:
            cached = _PROFILE_CACHE.get(target)
            if cached is not None:
                return cached
    data = json.loads(Path(target).read_text(encoding="utf-8"))
    with _CACHE_LOCK:
        _PROFILE_CACHE[target] = data
    return data


def build_runtime_env(engine: Path | str, shim: Path | str, *, base_env: dict[str, str] | None = None) -> dict[str, str]:
    """Construct the minimal worker environment using cached resolved paths."""
    engine_path = Path(resolve_binary_path(engine, strict=False))
    shim_path = resolve_binary_path(shim, strict=True)
    libraries = (str(engine_path / "bin-unlock-parallel"), str(engine_path / "cuda/lib"))
    env = dict(os.environ if base_env is None else base_env)
    env["LD_LIBRARY_PATH"] = ":".join(libraries)
    env["LD_PRELOAD"] = shim_path
    return env


def launch_worker(worker: Path | str, manifest: Path | str, env: dict[str, str], *, runner=subprocess.run) -> int:
    """Launch the compiled worker directly without shell overhead (shell=False)."""
    worker_path = resolve_binary_path(worker, strict=True)
    completed = runner(
        [worker_path, str(manifest)],
        env=env,
        shell=False,
        close_fds=True,
    )
    return int(completed.returncode)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("--engine", type=Path, required=True)
    parser.add_argument("--worker", "--probe", dest="worker", type=Path,
                        default=ROOT / "build/shino-engine-photon")
    parser.add_argument("--shim", type=Path, default=ROOT / "build/shino-photon-mmap.so")
    parser.add_argument("--cache", type=Path, default=Path(".photon/bundles"))
    args = parser.parse_args()

    from bundle import resolve

    try:
        if args.bundle.suffix.lower() != ".photon":
            raise ValueError("expected a .photon bundle")
        expected = load_profile()
        model = resolve(args.bundle, args.cache)
        for section in ("source", "hierarchy"):
            for key, value in expected[section].items():
                if model[section].get(key) != value:
                    raise ValueError(f"Inkling bundle does not match the runtime profile: {section}.{key}")
        config = {**expected, "source": model["source"], "hierarchy": model["hierarchy"]}
        env = build_runtime_env(args.engine, args.shim)
        with tempfile.TemporaryDirectory() as temporary:
            manifest = Path(temporary) / "manifest.json"
            manifest.write_text(json.dumps(config, separators=(",", ":")) + "\n", encoding="utf-8")
            return launch_worker(args.worker, manifest, env)
    except (OSError, ValueError, TypeError, KeyError) as error:
        parser.exit(1, f"shino-engine runtime: {error}\n")


if __name__ == "__main__":
    sys.exit(main())
