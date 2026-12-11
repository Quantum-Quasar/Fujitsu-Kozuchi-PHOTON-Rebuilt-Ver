"""Shared multi-GPU command-line options for Shino Engine."""

import math


def add_arguments(parser):
    parser.add_argument("--gpu-layers",type=int,
                        help="Layers to offload to the GPUs (default: all)")
    parser.add_argument("--split-mode",choices=("none","layer","row"),
                        help="How to split the model across GPUs (default: layer; use row for tensor parallelism)")
    parser.add_argument("--main-gpu",type=int,
                        help="GPU used when --split-mode none (default: 0)")
    parser.add_argument("--tensor-split",
                        help="Comma-separated GPU weights (advanced; default: automatic)")


def arguments(args):
    options=[]
    if args.gpu_layers is not None:
        options+=["--gpu-layers",str(args.gpu_layers)]
    if args.split_mode is not None:
        options+=["--split-mode",args.split_mode]
    if args.main_gpu is not None:
        options+=["--main-gpu",str(args.main_gpu)]
    if args.tensor_split is not None:
        options+=["--tensor-split",args.tensor_split]
    return options


def require_gpu(parser,args):
    if args.device not in ("cuda","gpu") and arguments(args):
        parser.error("GPU options require --device cuda or --device gpu")
    if args.gpu_layers is not None and not -1 <= args.gpu_layers <= 1000:
        parser.error("--gpu-layers must be between -1 and 1000")
    if args.main_gpu is not None and args.main_gpu < 0:
        parser.error("--main-gpu must be non-negative")
    if args.tensor_split is not None:
        try:
            weights=[float(item) for item in args.tensor_split.split(",")]
        except ValueError:
            parser.error("invalid --tensor-split (expected comma-separated numbers)")
        if not weights or any(not math.isfinite(w) or w < 0 for w in weights) \
                or not any(w > 0 for w in weights):
            parser.error("invalid --tensor-split (needs at least one positive weight)")
