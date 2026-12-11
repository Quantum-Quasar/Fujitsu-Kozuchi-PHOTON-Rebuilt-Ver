# Frozen header-first research replay

This optional Linux/CUDA replay uses the configuration behind the header-order experiment. The normal α1.4 command, photon.py chat --header-first, uses the built-in reader and the chat template's role header. This replay uses a separate worker with explicit task and readback token ranges. Its 28-token header includes system and task framing. The public Inkling CLI identifies the two user role and content markers instead.

The patch targets public commit 461efc21ab463b4076e134748c369a9ecdafc5b2 and reconstructs the native source used in the experiment. The fixture records one LongBench v2 development case's identifier, fixed ranges, and output checks. Obtain the dataset, prompt template and trained bundle separately.

## Build and replay one fixed case

Use the [main build instructions](../../README.md) for the pinned llama.cpp revision and build shared libraries with CUDA enabled. Install the OpenSSL development headers. Set LLAMA_SRC and LLAMA_LIB to the absolute paths to the checkout and its library output directory.

    replay_source=$(mktemp -d)
    git archive 461efc21ab463b4076e134748c369a9ecdafc5b2 src | tar -x -C "$replay_source"
    patch -d "$replay_source" -p1 < research/header-first-replay/frozen-worker.patch
    c++ -std=c++17 -O2 -I "$LLAMA_SRC/include" -I "$LLAMA_SRC/ggml/include" \
      -I "$LLAMA_SRC/vendor" "$replay_source/src/convert_unlock.cpp" -L "$LLAMA_LIB" \
      -Wl,-rpath,"$LLAMA_LIB" -lllama -lggml -lggml-base -lcrypto \
      -o "$replay_source/photon-header-order"

Use the trained Inkling .photon bundle with model SHA-256 7899c36e69527e24400ddc9c615ca11ea83158e9790b58eeb891d5bfa7a6350c and hierarchy SHA-256 0cb860cc83781acb16a184d7918c193dd3d8375479043ab338f00785b6bfcd9f. Supply the [LongBench v2](https://github.com/THUDM/LongBench) dataset JSON and matching default prompt template. The recorded equivalents had SHA-256 values 15d61c22d92c96900b3c4948b6aeea218d3214b676a65df48e7b8555604c7fe2 and 68a162252bc9ff71d5d7abca3d69bb31aac3c35f832d657a2866f2018b8a6950.

    python research/header-first-replay/replay.py model.photon \
      "$replay_source/photon-header-order" data.json prompt.txt

The test uses the case's context, question and four choices to form the prompt. It checks the rendered prompt, prompt and readback token IDs, header IDs, 16 conditioned rows and generated IDs. The case uses greedy generation with a 256-token limit and EOG-only stopping. Exact floating-point checks can depend on the backend and device.

## How the case ranges were selected

The ranges in frozen-case.json are half-open offsets in the complete tokenized prompt. The task spans bracket the document and the selected ranges lie inside it. The research reader began with the question-based, fixed-budget readback windows. It removed question terms, stop words and terms common to all four choices from each choice's lookup terms and looked up the top SQLite FTS5 BM25 passage for each choice, breaking ties by earlier position. It took the range atoms that intersected those passages and filled unused space from the remaining atoms in order of distance to the question-based windows, breaking ties by earlier position. If the fit could not preserve the exact original budget, it kept the question-based windows. This fixture reuses the saved ranges to verify the decoder and placement.
