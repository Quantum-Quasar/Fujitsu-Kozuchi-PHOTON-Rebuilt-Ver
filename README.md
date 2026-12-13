# PHOTON Rebuilt

Dr. Yuma Ichikawa of Fujitsu's Artificial Intelligence Research Institute granted permission to publish this independent implementation for **noncommercial, no-fee use only**.

PHOTON Rebuilt was independently implemented using the published PHOTON paper as a reference.  
This is an unofficial implementation, not an official Fujitsu project.

[日本語](README.ja.md) · [简体中文](README.zh-CN.md) · [Changelog](CHANGELOG.md) · [Credits](CREDITS.md) · [PHOTON-Adapter](PHOTON-ADAPTER.md)

PHOTON Rebuilt converts compatible GGUF text models into `.photon` bundles for local inference with PHOTON HierGen. **Shino Engine** is the runtime that runs these bundles. A bundle contains the original model weights, hierarchy weights, and runtime configuration. The original weights are stored byte for byte.

## α1.4.1 (experimental prerelease)

[α1.4.1 release notes](https://github.com/kiyo2010/Fujitsu-Kozuchi-PHOTON-Rebuilt-Ver/releases/tag/v1.4.1-alpha) · [Changelog](CHANGELOG.md)

α1.4.1 integrates eight community PRs. Experimental CUDA row splitting was smoke-tested with Inkling2-mini on an RTX 5090 and an RTX 3060 using a separately patched backend. Standard CUDA builds remain unchanged. See [the experiment instructions](experimental/cuda-row/README.md); no speed or accuracy gain is claimed.

Opt in to placing the archived user role header before the learned HierGen prefix with:

```bash
python photon.py chat model.photon --header-first
```

The flag requires an updated worker and a bundle with a learned converter. The built-in reader and default behavior are unchanged. The tested Inkling path adds two template role markers. Short uncompressed prompts and turns with a retained tool declaration or active turn prefix use the existing path.

On 60 previously evaluated LongBench v2 development questions, the public CLI went from 15 correct answers with α1.3 to 19 with α1.4 and `--header-first` (+6.67 percentage points, paired 95% CI −1.67 to +16.67). A general accuracy gain remains unverified. The optional [frozen research replay](research/header-first-replay/) uses a separate worker with a full task header and explicit original-text ranges.

For previous releases, see the [changelog](CHANGELOG.md).

This is an experimental version. You may encounter bugs.

Known issues:

- The model converter may not convert some models correctly, which can reduce the quality of the model's responses.
- Inference engine issues can reduce accuracy on long-document reading and comprehension tasks.

Pull requests that fix these issues are welcome.

## Linux setup (CPU)

Install Git, CMake 3.20 or later, a C/C++17 toolchain with `gcc` and `g++`, and Python 3.11 or later with `venv`. Then clone this repository and build the converter and Shino Engine's native worker with the same llama.cpp revision.

~~~sh
git clone https://github.com/kiyo2010/Fujitsu-Kozuchi-PHOTON-Rebuilt-Ver.git PHOTON-Rebuilt
cd PHOTON-Rebuilt
python3 -m venv ../photon-venv
. ../photon-venv/bin/activate
python -m pip install numpy jinja2

git clone https://github.com/ggml-org/llama.cpp.git ../llama.cpp
git -C ../llama.cpp checkout 527b67126edabbaec810786ef4ffa98046f6e7b0
python -m pip install ../llama.cpp/gguf-py
cmake -S ../llama.cpp -B ../llama.cpp/build -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON -DGGML_CUDA=OFF -DGGML_NATIVE=OFF -DGGML_OPENMP=OFF
cmake --build ../llama.cpp/build --target llama --parallel
python build.py --llama-source ../llama.cpp --llama-lib ../llama.cpp/build/bin

./shino-engine --help
./shino-engine chat --help
~~~

The same CLI provides conversion and chat. Both use the native worker at `.build/photon-core`. For another supported backend, point `--llama-source` and `--llama-lib` to matching sources and shared libraries.

The Linux CPU recipe uses publicly available llama.cpp sources. The [specialized JSON Lines benchmark worker](runtime/) is a separate entry point.

## Linux setup (CUDA)

For the public Inkling sample, build the backend from public sources with the [Linux CUDA setup guide](CUDA.md).

## Multiple GPUs

With `--device cuda`, Shino Engine uses every CUDA GPU that the native backend can see and splits the model across them by layer. The default split is weighted by free memory, so mixed-capacity systems work without extra flags. Models whose loop layers expand the logical layer count are split over their physical blocks, so the weights still reach every GPU. Set `CUDA_VISIBLE_DEVICES` before launch to restrict the visible GPUs.

~~~sh
./shino-engine devices
./shino-engine chat model.photon --device cuda
./shino-engine chat model.photon --device cuda --split-mode none --main-gpu 1
~~~

- `devices` lists the inference backends and GPUs detected by the native worker.
- `--gpu-layers N` offloads only N layers to the GPUs. The default is all layers.
- `--split-mode layer|none` selects the multi-GPU strategy. `layer` is the safe default; `none` keeps the whole model on one GPU.
- `--main-gpu N` selects the GPU used by `--split-mode none`.
- `--tensor-split W0,W1` overrides the automatic weighting (advanced). Values follow llama.cpp's logical layer count, which loop models expand, so the automatic split is usually better.

## macOS setup (Apple Silicon CPU)

Install the Xcode Command Line Tools, CMake 3.20 or later, and Python 3.11 or later.
Follow the Linux setup through the installation of `../llama.cpp/gguf-py` to
prepare the virtual environment and the pinned llama.cpp source. Then build
the CPU worker from that source with:

~~~sh
python build.py --llama-source ../llama.cpp
~~~

This produces `.build/photon-core` for conversion and chat.

To opt in to llama.cpp Metal offload on Apple Silicon, build a separate worker
and select it when running an existing bundle:

~~~sh
python build.py --llama-source ../llama.cpp --metal --output .build/photon-core-metal
./shino-engine chat model.photon --worker .build/photon-core-metal --device gpu
~~~

The default build and device remain CPU. Metal availability does not guarantee
that a particular GGUF and hierarchy sidecar will work.

## Windows x64 setup (CPU)

Install Python 3.12 with the `py` launcher, Git, CMake 3.20 or later, and Visual Studio Build Tools with the Desktop development with C++ workload. In PowerShell, clone the repository and build the same native worker for Windows.

~~~powershell
git clone https://github.com/kiyo2010/Fujitsu-Kozuchi-PHOTON-Rebuilt-Ver.git PHOTON-Rebuilt
Set-Location PHOTON-Rebuilt
py -3.12 -m pip install numpy jinja2
git clone https://github.com/ggml-org/llama.cpp.git ..\llama.cpp
git -C ..\llama.cpp checkout 527b67126edabbaec810786ef4ffa98046f6e7b0
py -3.12 -m pip install ..\llama.cpp\gguf-py
py -3.12 .\build.py --llama-source ..\llama.cpp
~~~

Start the converter and enter the source path at `GGUF>`. If the input is `model.gguf` and you use the default output path, the second command opens it.

~~~powershell
py -3.12 .\shino-engine
py -3.12 .\shino-engine chat .\.photon\model.photon --device cpu
~~~

For the Linux examples below, replace `./shino-engine` with `py -3.12 .\shino-engine` on Windows.

Install PyTorch and Transformers only for the Torch calibration backend. The native backend and prebuilt bundles use the base dependencies above.

## Windows ARM64, Vulkan, and CUDA setup

On Windows on ARM, install the ARM64 builds of Python 3.12 and CMake, and Visual Studio Build Tools with the C++ ARM64 build tools; `build.py` builds the worker for the architecture of the Python that runs it. To run on a GPU through Vulkan, also install the [Vulkan SDK](https://vulkan.lunarg.com/sdk/home) and add `--vulkan`. Keep the checkout at a short path such as `C:\src\PHOTON-Rebuilt`: the Vulkan build's nested paths approach Windows' 260-character limit.

~~~powershell
py -3.12 .\build.py --llama-source ..\llama.cpp --vulkan
py -3.12 .\shino-engine chat .\.photon\model.photon --device gpu
~~~

`--device gpu` takes a CUDA GPU first and otherwise the first other GPU that llama.cpp finds, integrated ones included; `--device cuda` takes a CUDA GPU only. On a laptop with Modern Standby, Windows moves the GPU's memory to system memory when the screen turns off, so keep the screen on while the model runs on the GPU.

The public Inkling sample ran this way on an NVIDIA RTX Spark N1X (Windows 11 ARM64, Vulkan SDK 1.4.363.0) with 49/49 layers on the GPU. This is a startup and generation check, not a speed or model-quality benchmark.

To run on an NVIDIA GPU through CUDA instead, install the [CUDA Toolkit](https://developer.nvidia.com/cuda-downloads) after Visual Studio Build Tools, so that its Visual Studio integration is installed, and add `--cuda`. Windows on ARM needs CUDA Toolkit 13.4 or later; use the `arm64` installer. Open a new terminal after the install so that the `CUDA_PATH` variables are set. On ARM64, the build compiles the CUDA kernels for the GPU it finds; this takes several minutes.

~~~powershell
py -3.12 .\build.py --llama-source ..\llama.cpp --cuda
py -3.12 .\shino-engine chat .\.photon\model.photon --device cuda
~~~

The worker loads the CUDA runtime and cuBLAS DLLs from `PATH`, where the CUDA Toolkit installer puts them. On the same RTX Spark N1X with CUDA Toolkit 13.5.1, the public Inkling sample ran with 49/49 layers on the GPU and generated about 49 tokens per second, against about 34 with Vulkan.

## Select a GGUF and convert it to `.photon`

1. Run `./shino-engine` in a terminal.
2. At the `GGUF>` prompt, enter the path to the GGUF file and press Enter. Enter paths with spaces directly at this prompt without adding quotes.
3. The converter prints the saved file path. For `model.gguf`, the default is `.photon/model.photon`.

You can also specify the input and output paths directly.

~~~sh
./shino-engine "/path/to/model.gguf" --output model.photon
~~~

If the hierarchy weights are stored separately, specify them with `--sidecar`.

~~~sh
./shino-engine "/path/to/model.gguf" --sidecar "/path/to/hierarchy.gguf" --output model.photon
~~~

Keep all parts of a split GGUF in the same directory and select any part. The converter merges the tensors into the `.photon` bundle without requantizing them. Allow temporary space for an additional merged GGUF while converting.

The converter checks the model's native token and latent input paths. For models with token-dependent layer inputs, it uses the backend's continuous latent path for the hierarchy and native token IDs for text. Matching hierarchy weights are verified by SHA-256. If no matching weights are available, the converter calibrates the sidecar with PyTorch or the native backend while keeping the base model fixed. For automatic backend selection use `--calibration-backend auto`. On a CUDA-enabled build, use `--calibration-device cuda` to run calibration on the GPU. Conversion ends after saving the bundle.

Native calibration records a teacher-forced validation loss, not a serving-quality result. Inspect `latent_serving_status` in the sidecar audit: `raw_only` means no latent prefix was used and default serving is ineligible; `teacher_only_latents` means the teacher used latent rows that default serving would skip. Neither is evidence of a calibrated latent serving path. `serving_eligible_unverified` still needs a serving-mode holdout, and `unverified_worker` means the worker did not report eligibility. These diagnostics do not change bundle loading or generation. Native calibration also reports reference-token NLL with the serving latent-prefix policy and configured raw retrieval budget. The audit records the candidate loss and its outcome separately from the final loss: a worse candidate is rejected, an exact tie is retained without claiming a serving improvement, and only a strictly lower loss is marked as improved. If experimental validation keeps the baseline, no serving candidate is scored. Neither metric tests free generation or tool-call accuracy; rebuild the worker if it cannot verify the serving-prefix policy.

To check a new architecture before conversion, use the worker built above:

```sh
.build/photon-core check-portable "/path/to/model.gguf"
```

Use an unsplit GGUF for this check. It loads the model on the CPU and checks its native token and continuous-input paths without training or writing a bundle. A successful check is not a model-quality result. `converter.py inspect` only reads GGUF metadata; an embedding tensor in that report does not prove the native check will pass.

## Start the engine

Pass the resulting file to `chat`. You can use the same command with an existing `.photon` file.

~~~sh
./shino-engine chat .photon/model.photon
~~~

Type a message at `You>` and press Enter to stream the response under `Shino Engine>`. The runtime uses the CPU by default. With a compatible CUDA build, select the GPU as follows.

~~~sh
./shino-engine chat .photon/model.photon --device cuda
~~~

On first launch, the engine verifies the weights and extracts them to `.photon/bundles` by default. Allow space for an extra copy of the weights. Use `--bundle-cache` to change the cache location.

## Commands

| Command or option | Purpose |
| --- | --- |
| `./shino-engine --help` | Show conversion options |
| `./shino-engine chat --help` | Show launch options |
| `--output model.photon` | Name the converted file |
| `--output-dir ./models` | Set the conversion output directory |
| `--sidecar hierarchy.gguf` | Choose hierarchy weights for conversion |
| `./shino-engine devices` | List the detected inference devices and GPUs |
| `chat ... --prompt "Hello" --max-tokens 128` | Generate one reply and exit |
| `chat ... --device cpu` / `--device cuda` / `--device gpu` | Select the inference device (`gpu`: CUDA, else another GPU such as Vulkan) |
| `chat ... --device cuda --tensor-split W0,W1` | Override the automatic multi-GPU weights (advanced) |
| `chat ... --device cuda --split-mode none --main-gpu 1` | Pin the model to one GPU |
| `chat ... --threads 4 --context 8192` | Set CPU threads and the context limit |
| `chat ... --bundle-cache ./cache` | Choose an extraction cache |
| `python3 converter.py inspect model.gguf` | Show the GGUF architecture and tensor metadata |
| `/clear` | Clear the current chat history |
| `/exit` / `/quit` | Exit the chat |

[PHOTON file format](PHOTON-FORMAT.md) · [CUDA runtime for JSON Lines applications](runtime/)

## Download a sample PHOTON model

[Kiyo1130/Inkling2-mini-unlock-PHOTON](https://huggingface.co/Kiyo1130/Inkling2-mini-unlock-PHOTON)

No Hugging Face sign-in is required for the download. Build the Inkling-compatible backend using the [Linux CUDA guide](CUDA.md), or use the CPU source build above. The model download does not include an executable.

## License

The [PHOTON Rebuilt Noncommercial No-Fee License](LICENSE) applies to the project's original implementation. Noncommercial, no-fee use has no duration or scale limit. The original PHOTON research, llama.cpp, and model weights retain their respective terms.

[Fujitsu's introduction to PHOTON](https://global.fujitsu/ja-jp/technology/research/article/topics/202606-photon-architecture) · [Original paper at ACL 2026](https://aclanthology.org/2026.acl-long.1778/)
