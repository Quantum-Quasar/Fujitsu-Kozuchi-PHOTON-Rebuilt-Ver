# PHOTON Rebuilt

本项目的独立重建实现获得了富士通人工智能研究所市川佑馬（Yuma Ichikawa）博士的公开许可，**仅限非商业且免费的使用**。

PHOTON Rebuilt 是参考公开发表的 PHOTON 论文独立实现的项目。  
这是非官方实现，并非富士通的官方项目。

[English](README.md) · [日本語](README.ja.md) · [更新日志](CHANGELOG.md) · [致谢](CREDITS.md) · [PHOTON-Adapter](PHOTON-ADAPTER.md)

PHOTON Rebuilt 将兼容的 GGUF 文本模型转换为 `.photon` 模型包，以便通过 PHOTON HierGen 在本地运行。**Shino Engine** 是加载这些模型包的运行时。模型包包含原模型权重、层级附加权重和运行配置。原模型权重按原字节保存。

## α1.4（试验版・预发布）

[α1.4 发布说明](https://github.com/kiyo2010/Fujitsu-Kozuchi-PHOTON-Rebuilt-Ver/releases/tag/v1.4-alpha) · [更新日志](CHANGELOG.md)

可用以下选项让已归档的用户角色标头先于训练好的 HierGen 潜在前缀进入局部解码器。

```bash
python photon.py chat model.photon --header-first
```

此选项需要新版 worker 和含已训练转换器的模型包。默认行为和内置检索保持不变。已测试的 Inkling 路径添加两个聊天模板的角色标记。未压缩的短输入以及保留工具声明或当前轮次前缀的输入沿用原有路径。

在先前评估过的 60 道 LongBench v2 开发题上，公开 CLI 的正确数由 15 增至 19（+6.67 个百分点，配对 95% 区间 −1.67 至 +16.67）。通用准确率提升仍待验证。[冻结研究版的复现步骤](research/header-first-replay/)使用独立的 worker、完整任务标头和指定的原文恢复范围。

## α1.3（试验版・预发布）

[α1.3 发布说明](https://github.com/kiyo2010/Fujitsu-Kozuchi-PHOTON-Rebuilt-Ver/releases/tag/v1.3-alpha) · [更新日志](CHANGELOG.md)

修复了严格 C++17 模式下的构建兼容性，以及记录召回和指令保留相关的问题。已验证 CPU 和 CUDA 的短文本生成，尚未证实长文本阅读有所改善。

α1.2.2 新增独立的 [PHOTON-Adapter](PHOTON-ADAPTER.md) 研究工具及 [HPC 模拟和试运行工具](HPC-AGENT.md)。常规 `.photon` 转换与推理不使用这些工具。尚未证实长文本阅读效果有所改善。

α1.2.1 降低了可选 PyTorch MTP 校准的内存占用。

α1.2 新增 Windows CUDA 构建。贡献者已在 Windows 11 ARM64 上验证，Windows x64 尚未验证。详见[更新日志](CHANGELOG.md)。

α1.1.1 新增 Apple Silicon CPU 构建、Windows ARM64 与 Vulkan 支持，并更新了校准和诊断测试。详见[更新日志](CHANGELOG.md)。

α1.1 新增对公开 Inkling `.photon` 示例模型的 Linux CUDA 推理支持。请参阅 [CUDA 安装说明](CUDA.md)。

这是试验版，可能会出现故障。

目前已确认以下问题与限制：

- 转换器可能无法正确转换某些模型，导致转换后的模型回答质量下降。
- 推理引擎的问题可能导致长文阅读理解的准确率下降。

欢迎提交修复这些问题的 Pull Request。

## Linux 环境准备（CPU）

安装 Git、CMake 3.20 或更高版本、包含 `gcc` 和 `g++` 的 C/C++17 工具链，以及支持 `venv` 的 Python 3.11 或更高版本。克隆仓库后，使用同一版本的 llama.cpp 构建转换器和 Shino Engine 共用的原生程序。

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

转换和对话使用同一个 CLI，均调用 `.build/photon-core`。如果使用其他兼容构建，请通过 `--llama-source` 和 `--llama-lib` 指定匹配的源码和共享库。

Linux CPU 版可使用公开的 llama.cpp 源码构建。[用于基准测试的 JSON Lines 程序](runtime/)采用另一条运行路径。

## Linux 环境准备（CUDA）

按照 [Linux CUDA 安装说明](CUDA.md) 从公开源码构建示例模型的后端。

## 使用多块 GPU

指定 `--device cuda` 后，Shino Engine 会使用原生后端可见的全部 CUDA GPU，并按层拆分模型。默认会根据各 GPU 的空闲显存自动分配，因此不同容量的 GPU 混用也无需额外参数。对于通过循环层扩展逻辑层数的模型，会按物理块分配，避免权重全部集中到第一块 GPU。若要限制可见的 GPU，请在启动前设置 `CUDA_VISIBLE_DEVICES`。

~~~sh
./shino-engine devices
./shino-engine chat model.photon --device cuda
./shino-engine chat model.photon --device cuda --split-mode none --main-gpu 1
~~~

- `devices` 列出原生程序检测到的推理后端与 GPU。
- `--gpu-layers N` 指定放到 GPU 上的层数，默认加载全部层。
- `--split-mode layer|none` 选择多 GPU 拆分方式，默认 `layer` 最稳妥；`none` 表示只用一块 GPU。
- `--main-gpu N` 指定 `--split-mode none` 时使用的 GPU。
- `--tensor-split W0,W1` 覆盖自动分配比例（高级）。数值对应 llama.cpp 的逻辑层数，循环层模型会扩展逻辑层，因此通常自动分配更合适。

## macOS 环境准备（Apple Silicon CPU）

安装 Xcode Command Line Tools、CMake 3.20 或更高版本，以及 Python 3.11 或更高版本。按照 Linux CPU 步骤执行到 `python -m pip install ../llama.cpp/gguf-py`，准备好虚拟环境和指定版本的 llama.cpp 源码。运行以下命令，构建用于转换和聊天的 CPU 程序 `.build/photon-core`。

~~~sh
python build.py --llama-source ../llama.cpp
~~~

在 Apple Silicon 上使用 Metal 时，请构建单独的运行程序，并在打开现有的 `.photon` 模型包时指定它。

~~~sh
python build.py --llama-source ../llama.cpp --metal --output .build/photon-core-metal
./shino-engine chat model.photon --worker .build/photon-core-metal --device gpu
~~~

默认构建和运行设备仍为 CPU。Metal 可用并不保证所有 GGUF 模型与层级附加权重的组合都能运行。

## Windows x64 环境准备（CPU）

安装带有 `py` 启动器的 Python 3.12、Git、CMake 3.20 或更高版本，以及 Visual Studio Build Tools 中的“使用 C++ 的桌面开发”工作负载。在 PowerShell 中克隆仓库并构建 Windows 原生程序。

~~~powershell
git clone https://github.com/kiyo2010/Fujitsu-Kozuchi-PHOTON-Rebuilt-Ver.git PHOTON-Rebuilt
Set-Location PHOTON-Rebuilt
py -3.12 -m pip install numpy jinja2
git clone https://github.com/ggml-org/llama.cpp.git ..\llama.cpp
git -C ..\llama.cpp checkout 527b67126edabbaec810786ef4ffa98046f6e7b0
py -3.12 -m pip install ..\llama.cpp\gguf-py
py -3.12 .\build.py --llama-source ..\llama.cpp
~~~

运行转换器，在 `GGUF>` 提示后输入文件路径。若输入为 `model.gguf` 并使用默认输出路径，可用第二条命令打开转换结果。

~~~powershell
py -3.12 .\shino-engine
py -3.12 .\shino-engine chat .\.photon\model.photon --device cpu
~~~

在 Windows 上执行下方的 Linux 示例时，请将 `./shino-engine` 替换为 `py -3.12 .\shino-engine`。

仅使用 PyTorch 校准后端时才需要安装 PyTorch 和 Transformers。原生校准及预先转换的模型包仅需上述基础依赖。

## Windows ARM64、Vulkan 与 CUDA 环境准备

在 Windows on ARM 上，请安装 ARM64 版的 Python 3.12 和 CMake，以及 Visual Studio Build Tools 中的 C++ ARM64 生成工具。`build.py` 会按照运行它的 Python 的架构构建工作程序。如需通过 Vulkan 使用 GPU，还需安装 [Vulkan SDK](https://vulkan.lunarg.com/sdk/home) 并加上 `--vulkan`。Vulkan 构建的嵌套路径接近 Windows 的 260 字符限制，请将仓库放在较短的路径下，例如 `C:\src\PHOTON-Rebuilt`。

~~~powershell
py -3.12 .\build.py --llama-source ..\llama.cpp --vulkan
py -3.12 .\shino-engine chat .\.photon\model.photon --device gpu
~~~

`--device gpu` 优先使用 CUDA GPU，否则使用 llama.cpp 找到的第一个其他 GPU（包括集成 GPU）；`--device cuda` 只使用 CUDA GPU。在支持现代待机的笔记本电脑上，屏幕关闭后 Windows 会把 GPU 的内存移到系统内存，因此在 GPU 上运行模型时请保持屏幕开启。

公开的 Inkling 示例已按此方法在 NVIDIA RTX Spark N1X（Windows 11 ARM64，Vulkan SDK 1.4.363.0）上运行，49/49 层加载到 GPU。这是启动与生成的确认，不是速度或模型质量的基准测试。

如需改用 CUDA 在 NVIDIA GPU 上运行，请在安装 Visual Studio Build Tools 之后安装 [CUDA Toolkit](https://developer.nvidia.com/cuda-downloads)（会同时安装 Visual Studio 集成），并加上 `--cuda`。Windows on ARM 需要 CUDA Toolkit 13.4 或更高版本，请使用 `arm64` 安装程序。安装后请打开新的终端，以便设置 `CUDA_PATH` 等环境变量。在 ARM64 上，构建会为找到的 GPU 编译 CUDA 内核，需要几分钟。

~~~powershell
py -3.12 .\build.py --llama-source ..\llama.cpp --cuda
py -3.12 .\shino-engine chat .\.photon\model.photon --device cuda
~~~

工作程序从 `PATH` 加载 CUDA 运行时和 cuBLAS 的 DLL（CUDA Toolkit 安装程序会将其加入 `PATH`）。在同一台 RTX Spark N1X 上使用 CUDA Toolkit 13.5.1 时，公开的 Inkling 示例 49/49 层加载到 GPU，生成速度约为每秒 49 个词元（Vulkan 约为 34 个）。

## 选择 GGUF 并转换为 `.photon`

1. 在终端运行 `./shino-engine`。
2. 出现 `GGUF>` 提示后，输入要转换的 GGUF 文件路径并按 Enter。路径中有空格时，也可以在提示符后直接输入，无需加引号。
3. 转换完成后会显示保存位置。输入文件为 `model.gguf` 时，默认保存为 `.photon/model.photon`。

也可以直接指定输入路径和输出文件。

~~~sh
./shino-engine "/path/to/model.gguf" --output model.photon
~~~

若层级权重存放在其他位置，可用 `--sidecar` 指定。

~~~sh
./shino-engine "/path/to/model.gguf" --sidecar "/path/to/hierarchy.gguf" --output model.photon
~~~

转换分片 GGUF 时，请将所有分片放在同一目录，然后选择任意一个分片。转换器会在不重新量化张量的情况下合并分片。转换过程中需要为合并后的 GGUF 预留临时磁盘空间。

转换器检查模型的原生 token 和连续潜在向量输入路径。对于依赖 token ID 的分层输入，层级使用后端的连续潜在向量路径，原文和生成使用原生 token ID。转换器使用 SHA-256 验证层级权重。若找不到匹配的权重，会通过 PyTorch 或原生后端校准层级权重，原模型权重保持固定。`--calibration-backend auto` 自动选择后端。使用启用了 CUDA 的构建时，`--calibration-device cuda` 可在 GPU 上校准。转换在保存文件后结束。

要在转换前检查新模型架构的兼容性，请使用上面构建的工作程序：

```sh
.build/photon-core check-portable "/path/to/model.gguf"
```

请使用未分片的 GGUF。该命令在 CPU 上加载模型，检查原生 token 输入和连续潜在向量输入，不进行训练，也不生成 `.photon` 模型包。通过检查不代表模型的推理质量达标。`converter.py inspect` 只读取 GGUF 元数据：即使显示了嵌入张量，也不表示此项检查一定能通过。

## 启动引擎

将生成的文件传给 `chat`。已有的 `.photon` 文件也可用相同方式启动。

~~~sh
./shino-engine chat .photon/model.photon
~~~

启动后，在 `You>` 输入消息并按 Enter，回复会在 `Shino Engine>` 后流式显示。默认使用 CPU。使用兼容的 CUDA 构建时，可按如下方式启用 GPU。

~~~sh
./shino-engine chat .photon/model.photon --device cuda
~~~

首次启动会验证权重，并默认解包到 `.photon/bundles`。请预留一份权重所需的额外磁盘空间。用 `--bundle-cache` 修改缓存位置。

## 命令

| 命令或选项 | 用途 |
| --- | --- |
| `./shino-engine --help` | 查看转换选项 |
| `./shino-engine chat --help` | 查看启动选项 |
| `--output model.photon` | 指定转换后的文件名 |
| `--output-dir ./models` | 指定转换输出目录 |
| `--sidecar hierarchy.gguf` | 指定转换使用的层级权重 |
| `./shino-engine devices` | 列出检测到的推理设备与 GPU |
| `chat ... --prompt "你好" --max-tokens 128` | 生成一次回复后退出 |
| `chat ... --device cpu` / `--device cuda` / `--device gpu` | 选择推理设备（`gpu`：CUDA，否则为 Vulkan 等其他 GPU） |
| `chat ... --device cuda --tensor-split W0,W1` | 覆盖多 GPU 自动分配比例（高级） |
| `chat ... --device cuda --split-mode none --main-gpu 1` | 固定使用一块 GPU |
| `chat ... --threads 4 --context 8192` | 设置 CPU 线程数和上下文长度上限 |
| `chat ... --bundle-cache ./cache` | 指定解包缓存位置 |
| `python3 converter.py inspect model.gguf` | 查看 GGUF 架构和张量元数据 |
| `/clear` | 清除当前对话历史 |
| `/exit` / `/quit` | 退出对话 |

[PHOTON 文件格式](PHOTON-FORMAT.md) · [面向 JSON Lines 应用的 CUDA 运行时](runtime/)

## 下载 PHOTON 模型（示例）

[Kiyo1130/Inkling2-mini-unlock-PHOTON](https://huggingface.co/Kiyo1130/Inkling2-mini-unlock-PHOTON)

下载无需登录 Hugging Face。运行所需的后端可按 [Linux CUDA 安装说明](CUDA.md) 或上述 CPU 步骤构建；模型下载不含可执行文件。

## 许可证

[PHOTON Rebuilt Noncommercial No-Fee License](LICENSE) 适用于本项目的原创实现。非商业且免费的使用没有期限或规模限制。PHOTON 原始研究、llama.cpp 和模型权重适用各自的条款。

[富士通的 PHOTON 论文介绍](https://global.fujitsu/ja-jp/technology/research/article/topics/202606-photon-architecture) · [PHOTON 原始论文（ACL 2026）](https://aclanthology.org/2026.acl-long.1778/)
