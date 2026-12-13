# Experimental CUDA row splitting for PHOTON Rebuilt

This opt-in prototype restores the split-buffer hook removed upstream. It uses
llama.cpp pin `527b67126edabbaec810786ef4ffa98046f6e7b0`. It shards eligible
plain 2D F32/F16/BF16/Q8_0 weight matrices by output rows and computes each
nonempty shard on its own GPU. It stages activations through host memory, uses
each card's ordinary cuBLAS path, then gathers the output. It does not replace
the normal path, advertise a speedup, distribute the KV across rows, or shard
MoE expert/unsupported weights. Normal llama.cpp placement applies to weights
that cannot be sharded.

1. On a dedicated clean checkout of that pin, run
   `python /path/to/PHOTON/experimental/cuda-row/prepare.py /path/to/llama.cpp`.
   Never run this on a shared or production checkout.
2. Build that checkout with the CUDA instructions in the project's `CUDA.md`.
   Compile for all participating GPU architectures, for example
   `-DCMAKE_CUDA_ARCHITECTURES='86-real;120a-real'`.
3. Build the PHOTON worker against that exact backend, then use
   `shino-engine chat BUNDLE --device cuda --split-mode row`.
4. `PHOTON_ROW_TRACE=1` prints early per-device sharded matmul events.
   Verify nonempty row ranges on both devices; listing two GPUs or allocating
   VRAM alone is not evidence of row splitting. `row-smoke.cpp` checks the
   split weight round trip and explicit reference GEMM in isolation.

Current limitations: reference implementation, host copies and synchronization,
no speed or quality claim. This is an opt-in experiment, not a supported default. Validate
normal F16 KV, with MTP and fast prefill off, before combining optional paths.

Alpha 1.4.1 smoke test: Inkling2-mini Unlock, RTX 5090 + RTX 3060,
row split 99:1, context 2048, short Japanese generation. The trace showed
both devices computing nonempty output rows. This did not benchmark speed,
long-context quality, other split ratios, or compatibility with optional modes.
