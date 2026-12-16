"""Serve JSON Lines requests with the Shino Engine CUDA worker for Inkling."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile


ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))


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
        # Validate worker, shim, and engine paths before unpacking a multi-GB bundle.
        worker = args.worker.resolve(strict=True)
        shim = args.shim.resolve(strict=True)
        engine = args.engine.resolve(strict=True)
        expected = json.loads((ROOT / "inkling-profile.json").read_text())
        model = resolve(args.bundle, args.cache)
        for section in ("source", "hierarchy"):
            for key, value in expected[section].items():
                if model[section].get(key) != value:
                    raise ValueError(f"Inkling bundle does not match the runtime profile: {section}.{key}")
        config = {**expected, "source": model["source"], "hierarchy": model["hierarchy"]}
        libraries = [engine / "bin-unlock-parallel", engine / "cuda/lib"]
        ld_path = ":".join(map(str, libraries))
        if os.environ.get("LD_LIBRARY_PATH"):
            ld_path = f"{ld_path}:{os.environ['LD_LIBRARY_PATH']}"
        ld_preload = str(shim)
        if os.environ.get("LD_PRELOAD"):
            ld_preload = f"{ld_preload}:{os.environ['LD_PRELOAD']}"
        env = {
            **os.environ,
            "LD_LIBRARY_PATH": ld_path,
            "LD_PRELOAD": ld_preload,
        }
        if hasattr(os, "execve") and os.name != "nt":
            # Persist manifest in the resolved cache folder and replace the Python parent
            # process via execve (saves ~25-40 MB resident RAM and preserves signal delivery).
            manifest = Path(model["source"]["path"]).parent / "runtime-manifest.json"
            tmp = manifest.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(config, separators=(",", ":")) + "\n")
            os.replace(tmp, manifest)
            os.execve(str(worker), [str(worker), str(manifest)], env)
        with tempfile.TemporaryDirectory() as temporary:
            manifest = Path(temporary) / "manifest.json"
            manifest.write_text(json.dumps(config) + "\n")
            return subprocess.run([worker, manifest], env=env).returncode
    except (OSError, ValueError, TypeError, KeyError) as error:
        parser.exit(1, f"shino-engine runtime: {error}\n")


if __name__ == "__main__":
    sys.exit(main())
