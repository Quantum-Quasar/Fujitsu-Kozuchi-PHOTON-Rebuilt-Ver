"""Prepare a dedicated pinned llama.cpp source checkout for a CUDA row prototype."""
import hashlib
from pathlib import Path
import runpy
import shutil
import sys

if len(sys.argv) != 2:
    raise SystemExit("Usage: python prepare.py /path/to/dedicated/llama.cpp-checkout")
here = Path(__file__).resolve().parent
cuda = Path(sys.argv[1]).resolve() / "ggml/src/ggml-cuda"
original = cuda / "ggml-cuda.cu"
expected = "d9441964c80d8cf7b765154a669c4bdc9a8bdaf01d1f9555332cb227d9d88904"
if hashlib.sha256(original.read_bytes()).hexdigest() != expected:
    raise SystemExit("An untouched llama.cpp CUDA source at pin 527b671 is required.")
temporary = cuda / ".photon-row-ggml-cuda.cu.tmp"
if any((cuda / n).exists() for n in (temporary.name, "row-split-buffer.inc", "row-split-matmul.inc")):
    raise SystemExit("An experimental output already exists. Use a fresh checkout.")
sys.argv[:] = [str(here / "apply-row.py"), str(original), str(temporary)]
runpy.run_path(sys.argv[0], run_name="__main__")
for name in ("row-split-buffer.inc", "row-split-matmul.inc"):
    shutil.copyfile(here / name, cuda / name)
temporary.replace(original)
