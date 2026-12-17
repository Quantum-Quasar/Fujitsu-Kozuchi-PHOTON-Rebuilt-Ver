"""Shared multi-GPU command-line options, cached GPU probing, and bandwidth-weighted splitting for Shino Engine."""

from dataclasses import dataclass
import math
import subprocess
import threading


@dataclass(frozen=True)
class GPUInfo:
    index: int
    name: str
    memory_total_mib: int
    memory_free_mib: int
    memory_bandwidth_gbps: float | None = None


# Peak memory bandwidth estimates (GB/s) for common NVIDIA accelerators when
# nvidia-smi does not expose peak bandwidth directly.
_KNOWN_GPU_BANDWIDTH_GBPS = (
    ("B200", 8000.0),
    ("H200", 4800.0),
    ("H100 SXM", 3350.0),
    ("H100 80GB HBM3", 3350.0),
    ("H100 PCIe", 2000.0),
    ("H100", 2000.0),
    ("A100-SXM4-80GB", 2039.0),
    ("A100 80GB", 1935.0),
    ("A100-SXM4-40GB", 1555.0),
    ("A100", 1555.0),
    ("RTX 5090", 1792.0),
    ("RTX 4090", 1008.0),
    ("RTX 4080 SUPER", 736.0),
    ("RTX 4080", 717.0),
    ("RTX 3090 Ti", 1008.0),
    ("RTX 3090", 936.0),
    ("RTX 3080 Ti", 912.0),
    ("RTX 3080", 760.0),
    ("RTX 6000 Ada", 960.0),
    ("L40S", 864.0),
    ("L40", 864.0),
    ("A6000", 768.0),
    ("V100", 900.0),
    ("A10G", 600.0),
    ("A10", 600.0),
    ("T4", 320.0),
    ("L4", 300.0),
)

_GPU_PROBE_LOCK = threading.Lock()
_GPU_PROBE_CACHE: tuple[GPUInfo, ...] | None = None


def estimate_gpu_bandwidth_gbps(name: str) -> float | None:
    """Estimate peak memory bandwidth (GB/s) from a GPU model string."""
    upper = name.upper()
    for token, gbps in _KNOWN_GPU_BANDWIDTH_GBPS:
        if token.upper() in upper:
            return gbps
    return None


def clear_gpu_probe_cache() -> None:
    """Clear the in-process cached nvidia-smi GPU probe results."""
    global _GPU_PROBE_CACHE
    with _GPU_PROBE_LOCK:
        _GPU_PROBE_CACHE = None


def _parse_nvidia_smi_output(stdout: str) -> tuple[GPUInfo, ...]:
    gpus: list[GPUInfo] = []
    for raw_line in stdout.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        parts = [part.strip() for part in line.split(",")]
        if len(parts) < 4:
            continue
        try:
            index = int(parts[0])
            name = parts[1]
            total_mib = int(float(parts[2]))
            free_mib = int(float(parts[3]))
        except ValueError:
            continue
        gpus.append(
            GPUInfo(
                index=index,
                name=name,
                memory_total_mib=total_mib,
                memory_free_mib=free_mib,
                memory_bandwidth_gbps=estimate_gpu_bandwidth_gbps(name),
            )
        )
    return tuple(gpus)


def probe_gpus(*, refresh: bool = False, timeout: float = 5.0, runner=subprocess.run) -> tuple[GPUInfo, ...]:
    """Probe visible NVIDIA GPUs via a single cached nvidia-smi invocation.

    Subsequent calls return the cached topology tuple without spawning a
    subprocess unless ``refresh=True`` is specified.
    """
    global _GPU_PROBE_CACHE
    if not refresh:
        with _GPU_PROBE_LOCK:
            if _GPU_PROBE_CACHE is not None:
                return _GPU_PROBE_CACHE

    command = [
        "nvidia-smi",
        "--query-gpu=index,name,memory.total,memory.free",
        "--format=csv,noheader,nounits",
    ]
    try:
        completed = runner(
            command,
            capture_output=True,
            text=True,
            check=False,
            timeout=timeout,
            shell=False,
        )
        result = _parse_nvidia_smi_output(completed.stdout) if completed.returncode == 0 else ()
    except (OSError, subprocess.SubprocessError):
        result = ()

    with _GPU_PROBE_LOCK:
        _GPU_PROBE_CACHE = result
    return result


def _extract_metric(gpu, *keys: str) -> float | None:
    for key in keys:
        value = gpu.get(key) if isinstance(gpu, dict) else getattr(gpu, key, None)
        if value is not None:
            try:
                num = float(value)
            except (TypeError, ValueError):
                continue
            if math.isfinite(num) and num > 0.0:
                return num
    return None


def compute_bandwidth_row_split(gpus, total_rows: int, align: int = 64) -> list[int]:
    """Compute align-row-aligned row splits proportional to GPU memory bandwidth.

    Falls back to total/free VRAM when bandwidth is unavailable for any GPU,
    and to uniform weights when neither metric is positive.
    """
    gpu_list = list(gpus)
    if not gpu_list:
        raise ValueError("gpus must be non-empty")
    if total_rows < 0:
        raise ValueError("total_rows must be non-negative")
    if align <= 0:
        raise ValueError("align must be positive")
    if total_rows == 0:
        return [0] * len(gpu_list)

    bw_weights = [_extract_metric(g, "memory_bandwidth_gbps", "bandwidth_gbps", "bandwidth") for g in gpu_list]
    if all(w is not None for w in bw_weights):
        weights = [float(w) for w in bw_weights]  # type: ignore[arg-type]
    else:
        vram_weights = [
            _extract_metric(g, "memory_total_mib", "vram_mib", "memory_free_mib", "vram_gb")
            for g in gpu_list
        ]
        if all(w is not None for w in vram_weights):
            weights = [float(w) for w in vram_weights]  # type: ignore[arg-type]
        else:
            weights = [1.0] * len(gpu_list)

    weight_sum = sum(weights)
    total_blocks = total_rows // align
    leftover_rows = total_rows - total_blocks * align

    raw_blocks = [total_blocks * (w / weight_sum) for w in weights]
    blocks = [int(math.floor(x)) for x in raw_blocks]
    remainder = total_blocks - sum(blocks)

    if remainder > 0:
        order = sorted(
            range(len(gpu_list)),
            key=lambda i: (-(raw_blocks[i] - blocks[i]), -weights[i], i),
        )
        for idx in order[:remainder]:
            blocks[idx] += 1

    rows = [b * align for b in blocks]
    if leftover_rows > 0:
        strongest = max(range(len(gpu_list)), key=lambda i: (weights[i], -i))
        rows[strongest] += leftover_rows
    return rows


def format_tensor_split(row_splits) -> str:
    """Format integer row splits as a normalized comma-separated --tensor-split string."""
    splits = [int(r) for r in row_splits]
    total = sum(splits)
    if not splits or total <= 0:
        raise ValueError("row_splits must have a positive sum")
    return ",".join(f"{r / total:.6f}".rstrip("0").rstrip(".") or "0" for r in splits)


def add_arguments(parser):
    parser.add_argument("--gpu-layers", type=int,
                        help="Layers to offload to the GPUs (default: all)")
    parser.add_argument("--split-mode", choices=("none", "layer", "row"),
                        help="How to split the model across GPUs (default: layer; use row for tensor parallelism)")
    parser.add_argument("--main-gpu", type=int,
                        help="GPU used when --split-mode none (default: 0)")
    parser.add_argument("--tensor-split",
                        help="Comma-separated GPU weights (advanced; default: automatic)")


def arguments(args):
    options = []
    if args.gpu_layers is not None:
        options += ["--gpu-layers", str(args.gpu_layers)]
    if args.split_mode is not None:
        options += ["--split-mode", args.split_mode]
    if args.main_gpu is not None:
        options += ["--main-gpu", str(args.main_gpu)]
    if args.tensor_split is not None:
        options += ["--tensor-split", args.tensor_split]
    return options


def require_gpu(parser, args):
    if args.device not in ("cuda", "gpu") and arguments(args):
        parser.error("GPU options require --device cuda or --device gpu")
    if args.gpu_layers is not None and not -1 <= args.gpu_layers <= 1000:
        parser.error("--gpu-layers must be between -1 and 1000")
    if args.main_gpu is not None and args.main_gpu < 0:
        parser.error("--main-gpu must be non-negative")
    if args.tensor_split is not None:
        try:
            weights = [float(item) for item in args.tensor_split.split(",")]
        except ValueError:
            parser.error("invalid --tensor-split (expected comma-separated numbers)")
        if not weights or any(not math.isfinite(w) or w < 0 for w in weights) \
                or not any(w > 0 for w in weights):
            parser.error("invalid --tensor-split (needs at least one positive weight)")
