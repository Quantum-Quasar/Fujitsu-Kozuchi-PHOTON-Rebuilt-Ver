# PHOTON Rebuilt

本再構築実装は、富士通人工知能研究所の市川佑馬博士より、**非商用かつ無償での利用に限る**条件で公開の許可をいただいています。

PHOTON Rebuiltは、PHOTONの公開論文を参考にした独自実装です。  
これは富士通の公式ではなく、“非公式”です。

[English](README.md) · [简体中文](README.zh-CN.md) · [更新履歴](CHANGELOG.md) · [クレジット](CREDITS.md) · [PHOTON-Adapter](PHOTON-ADAPTER.md)

PHOTON Rebuiltは、対応するGGUFテキストモデルを `.photon` に変換し、PHOTON HierGenでローカル推論を行うプロジェクトです。**Shino Engine** は、`.photon` を実行するランタイムです。元モデルの重み、階層追加重み、実行設定を一つのファイルに収録します。元の重みはバイト単位でそのまま格納します。

## α1.4（試験版・プレリリース）

[α1.4のリリースノート](https://github.com/kiyo2010/Fujitsu-Kozuchi-PHOTON-Rebuilt-Ver/releases/tag/v1.4-alpha) · [更新履歴](CHANGELOG.md)

次のオプションで、アーカイブ済みのユーザーロールヘッダを、学習済みHierGenの潜在行より先に局所デコーダへ渡せます。

```bash
python photon.py chat model.photon --header-first
```

新版ワーカーと学習済み変換器を含むバンドルが必要です。原文検索と既定動作は従来どおりです。確認したInklingでは、チャットテンプレートのロール境界を示す2トークンを追加します。圧縮されない短文と、ツール宣言または進行中のターンの前置きが保持される場合は、従来の経路を使います。

既評価のLongBench v2開発60問では、公開CLIの正答数が15から19になりました（+6.67ポイント、対応95% CI −1.67〜+16.67）。一般的な精度向上は未確認です。タスクヘッダ全体と明示的な原文復元範囲を使う実験は、[凍結研究版の再現手順](research/header-first-replay/)に分けています。

## α1.3（試験版・プレリリース）

[α1.3のリリースノート](https://github.com/kiyo2010/Fujitsu-Kozuchi-PHOTON-Rebuilt-Ver/releases/tag/v1.3-alpha) · [更新履歴](CHANGELOG.md)

厳格なC++17でのビルド互換性と、記録の復元・指示の保持に関する不具合を修正しました。CPUとCUDAで短文生成を確認済みです。長文読解の改善は未確認です。

α1.2.2では、[PHOTON-Adapter](PHOTON-ADAPTER.md)を独立した研究機能として追加し、[HPCの模擬実行とドライラン](HPC-AGENT.md)に対応しました。通常の `.photon` 変換・推論では使いません。長文読解の改善は確認されていません。

α1.2.1では、オプションのPyTorch MTP校正のメモリ使用量を削減しました。

α1.2ではWindowsのCUDAビルドに対応しました。投稿者がWindows 11 ARM64で確認済みで、Windows x64は未検証です。詳しくは[更新履歴](CHANGELOG.md)をご覧ください。

α1.1.1では、Apple SiliconのCPUビルド、Windows ARM64・Vulkan対応、校正の修正と診断テストを追加しました。詳しくは[更新履歴](CHANGELOG.md)をご覧ください。

α1.1では、公開Inklingサンプル（`.photon`）をLinux上でCUDA推論できるようになりました。[CUDAセットアップ](CUDA.md)をご覧ください。

これは試験版です。不具合が発生する可能性があります。

現在、以下の不具合・制約を確認しています。

- 一部のモデルで変換が正常に行われず、変換後の応答品質が低下することがあります。
- 推論エンジンの不具合により、長文読解の精度が低下することがあります。

これらの不具合を修正するプルリクエストを歓迎します。

## Linuxでの準備（CPU）

Git、CMake 3.20以降、`gcc` と `g++` を含むC/C++17ツールチェーン、`venv` が使えるPython 3.11以降をインストールします。以下の手順でリポジトリを取得し、同じリビジョンのllama.cppを使って変換器とShino Engineが共用するネイティブワーカーをビルドします。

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

同じCLIから変換とチャットを実行できます。どちらも `.build/photon-core` を使います。別の対応ビルドを使う場合は、`--llama-source` と `--llama-lib` に対応するソースと共有ライブラリを指定してください。

LinuxのCPU版は公開されているllama.cppからビルドできます。[ベンチマーク向けJSON Linesワーカー](runtime/)は別の実行経路です。

## Linuxでの準備（CUDA）

公開サンプル用バックエンドは、[Linux CUDAセットアップ](CUDA.md)の手順で公開ソースからビルドできます。

## 複数GPUで動かす

`--device cuda` を指定すると、ネイティブバックエンドから見えるCUDA GPUをすべて使い、モデルをレイヤー単位で分散します。既定では各GPUの空きメモリ量に応じて自動配分するため、容量の異なるGPUを混在させても追加指定は不要です。ループ層で論理レイヤー数が増えるモデルでは、物理ブロック単位で配分するため、ウェイトがすべて1枚目のGPUに集中しません。使用するGPUを絞る場合は、起動前に `CUDA_VISIBLE_DEVICES` を設定します。

~~~sh
./shino-engine devices
./shino-engine chat model.photon --device cuda
./shino-engine chat model.photon --device cuda --split-mode none --main-gpu 1
~~~

- `devices` はネイティブワーカーが検出した推論バックエンドとGPUを一覧表示します。
- `--gpu-layers N` はGPUへ載せるレイヤー数を指定します。既定は全レイヤーです。
- `--split-mode layer|none` は複数GPUへの分散方法を指定します。既定の `layer` が安全です。`none` は1枚のGPUにまとめます。
- `--main-gpu N` は `--split-mode none` のときに使うGPUを指定します。
- `--tensor-split W0,W1` は自動配分を上書きします（上級者向け）。値はllama.cppの論理レイヤー数に対応し、ループ層モデルでは拡張されるため、通常は自動配分の方が適切です。

## macOSでの準備（Apple Silicon CPU）

Xcode Command Line Tools、CMake 3.20以降、Python 3.11以降を用意します。LinuxのCPU手順にある `python -m pip install ../llama.cpp/gguf-py` までを実行し、仮想環境と指定リビジョンのllama.cppを準備します。次のコマンドで、変換とチャットに使うCPUワーカー `.build/photon-core` をビルドします。

~~~sh
python build.py --llama-source ../llama.cpp
~~~

Apple SiliconでMetalを使う場合は、CPU版とは別のワーカーをビルドし、既存の `.photon` モデルを開くときに指定します。

~~~sh
python build.py --llama-source ../llama.cpp --metal --output .build/photon-core-metal
./shino-engine chat model.photon --worker .build/photon-core-metal --device gpu
~~~

既定のビルドと実行デバイスはCPUのままです。Metalが利用できても、すべてのGGUFと階層追加重みの組み合わせで動作するとは限りません。

## Windows x64での準備（CPU）

Python 3.12と `py` ランチャー、Git、CMake 3.20以降、Visual Studio Build Toolsの「C++によるデスクトップ開発」をインストールします。PowerShellでリポジトリを取得し、Windows用のネイティブワーカーをビルドします。

~~~powershell
git clone https://github.com/kiyo2010/Fujitsu-Kozuchi-PHOTON-Rebuilt-Ver.git PHOTON-Rebuilt
Set-Location PHOTON-Rebuilt
py -3.12 -m pip install numpy jinja2
git clone https://github.com/ggml-org/llama.cpp.git ..\llama.cpp
git -C ..\llama.cpp checkout 527b67126edabbaec810786ef4ffa98046f6e7b0
py -3.12 -m pip install ..\llama.cpp\gguf-py
py -3.12 .\build.py --llama-source ..\llama.cpp
~~~

次のコマンドで変換を開始し、`GGUF>` にファイルのパスを入力します。既定の出力名を使った場合、入力が `model.gguf` なら、2行目でそのファイルを開けます。

~~~powershell
py -3.12 .\shino-engine
py -3.12 .\shino-engine chat .\.photon\model.photon --device cpu
~~~

以下のLinux向けの例をWindowsで実行する場合は、`./shino-engine` を `py -3.12 .\shino-engine` に置き換えてください。

PyTorchとTransformersは、PyTorchによる校正を使う場合にインストールしてください。ネイティブ校正と変換済みバンドルは上の基本依存関係で動作します。

## Windows ARM64、Vulkan、CUDAでの準備

Windows on ARMでは、Python 3.12とCMakeのARM64版、Visual Studio Build ToolsのC++ ARM64ビルドツールをインストールします。`build.py` は、実行したPythonと同じアーキテクチャ向けにワーカーをビルドします。VulkanでGPUを使う場合は、[Vulkan SDK](https://vulkan.lunarg.com/sdk/home)もインストールし、`--vulkan` を付けます。Vulkan版のビルドは入れ子になったパスがWindowsの260文字の上限に近づくため、`C:\src\PHOTON-Rebuilt` のような短い場所に取得してください。

~~~powershell
py -3.12 .\build.py --llama-source ..\llama.cpp --vulkan
py -3.12 .\shino-engine chat .\.photon\model.photon --device gpu
~~~

`--device gpu` はCUDAのGPUを優先し、なければllama.cppが最初に見つけたほかのGPU（内蔵GPUを含む）を使います。`--device cuda` はCUDAのGPUだけを使います。モダンスタンバイ対応のノートPCでは、画面が消えるとWindowsがGPUのメモリをシステムメモリへ移すため、GPUで動かしている間は画面を消さないでください。

公開Inklingサンプルは、この手順でNVIDIA RTX Spark N1X（Windows 11 ARM64、Vulkan SDK 1.4.363.0）上で49/49層をGPUに載せて動作しました。これは起動と生成の確認で、速度やモデル品質のベンチマークではありません。

代わりにCUDAでNVIDIAのGPUを使う場合は、Visual Studio Build Toolsの後に[CUDA Toolkit](https://developer.nvidia.com/cuda-downloads)をインストールし（Visual Studioとの連携も入ります）、`--cuda` を付けます。Windows on ARMではCUDA Toolkit 13.4以降の `arm64` 版のインストーラーを使います。インストール後は、`CUDA_PATH` などの環境変数が入るように新しいターミナルを開いてください。ARM64では見つかったGPU向けにCUDAのカーネルをコンパイルするため、ビルドに数分かかります。

~~~powershell
py -3.12 .\build.py --llama-source ..\llama.cpp --cuda
py -3.12 .\shino-engine chat .\.photon\model.photon --device cuda
~~~

ワーカーはCUDAランタイムとcuBLASのDLLを `PATH` から読み込みます（CUDA Toolkitのインストーラーが `PATH` に追加します）。同じRTX Spark N1XとCUDA Toolkit 13.5.1で、公開Inklingサンプルは49/49層をGPUに載せて動作し、生成は毎秒約49トークンでした（Vulkanでは約34トークン）。

## GGUFを選択して `.photon` に変換する

1. ターミナルで `./shino-engine` を実行します。
2. `GGUF>` と表示されたら、変換したいGGUFのパスを入力してEnterを押します。パスに空白があっても、ここでは引用符を付けずに入力できます。
3. 変換が終わると保存先が表示されます。入力が `model.gguf` なら、既定の保存先は `.photon/model.photon` です。

パスと保存先をコマンドで直接指定することもできます。

~~~sh
./shino-engine "/path/to/model.gguf" --output model.photon
~~~

階層追加重みを別の場所に置いている場合は `--sidecar` で指定します。

~~~sh
./shino-engine "/path/to/model.gguf" --sidecar "/path/to/hierarchy.gguf" --output model.photon
~~~

分割GGUFは全パートを同じディレクトリに置き、いずれかのパートを選択します。テンソルは再量子化せずに統合します。変換中は、統合後のGGUF 1個分の一時ディスク容量も必要です。

変換器は、モデルが通常のトークン入力と連続潜在ベクトルの入力を処理できることを確認します。トークンIDに依存する層を持つモデルでは、階層にはバックエンドの連続潜在経路を使い、原文と生成にはトークンIDを使います。階層追加重みは元のGGUFのSHA-256で照合します。一致する重みがなければ、元の重みを固定したまま追加重みをPyTorchまたはネイティブバックエンドで校正します。自動選択は `--calibration-backend auto`、CUDA対応ビルドでのGPU校正は `--calibration-device cuda` です。変換は `.photon` の保存で終了します。

変換前に新しいモデルアーキテクチャとの互換性を確認するには、上でビルドしたワーカーを使います。

```sh
.build/photon-core check-portable "/path/to/model.gguf"
```

この確認には分割されていないGGUFを使います。モデルをCPUに読み込み、通常のトークン入力と連続潜在ベクトル入力の両方を検査します。追加学習や `.photon` の書き出しは行いません。通過しても推論精度を保証するものではありません。`converter.py inspect` はメタデータのみを読むため、埋め込みテンソルが表示されても、この確認を通るとは限りません。

## エンジンを起動する

手順どおりに対話式で変換した場合は、生成されたファイルを `chat` に渡します。配布済みの `.photon` ファイルも同じコマンドで開けます。

~~~sh
./shino-engine chat .photon/model.photon
~~~

起動後は `You>` にメッセージを入力してEnterを押すと、`Shino Engine>` に応答が流れます。既定ではCPUを使用します。CUDA対応ビルドでGPUを使う場合は、次のように指定します。

~~~sh
./shino-engine chat .photon/model.photon --device cuda
~~~

初回は重みを検証し、既定で `.photon/bundles` に展開します。重みのコピー分の空き容量が必要です。保存先は `--bundle-cache` で変更できます。

## コマンド一覧

| コマンド・オプション | 用途 |
| --- | --- |
| `./shino-engine --help` | 変換オプションを表示 |
| `./shino-engine chat --help` | 起動オプションを表示 |
| `--output model.photon` | 変換後のファイル名を指定 |
| `--output-dir ./models` | 変換後のファイルの保存先を指定 |
| `--sidecar hierarchy.gguf` | 変換に使う階層追加重みを指定 |
| `./shino-engine devices` | 検出された推論デバイスとGPUを一覧表示 |
| `chat ... --prompt "こんにちは" --max-tokens 128` | 1回だけ応答を生成して終了 |
| `chat ... --device cpu` / `--device cuda` / `--device gpu` | 推論デバイスを選択（`gpu`: CUDA、なければVulkanなどほかのGPU） |
| `chat ... --device cuda --tensor-split W0,W1` | 複数GPUの自動配分を上書き（上級者向け） |
| `chat ... --device cuda --split-mode none --main-gpu 1` | 1枚のGPUに固定 |
| `chat ... --threads 4 --context 8192` | CPUスレッド数とコンテキスト長の上限を指定 |
| `chat ... --bundle-cache ./cache` | 推論時の展開キャッシュを指定 |
| `python3 converter.py inspect model.gguf` | GGUFのアーキテクチャやテンソル情報を表示 |
| `/clear` | チャット中の会話履歴を消去 |
| `/exit` / `/quit` | チャットを終了 |

[PHOTONファイル形式](PHOTON-FORMAT.md) · [JSON Lines連携用のCUDAランタイム](runtime/)

## ダウンロードモデル（サンプル）

[Kiyo1130/Inkling2-mini-unlock-PHOTON](https://huggingface.co/Kiyo1130/Inkling2-mini-unlock-PHOTON)

ダウンロードにHugging Faceへのログインは不要です。実行用バックエンドは、[Linux CUDAセットアップ](CUDA.md)または上記のCPU手順でビルドしてください。モデルに実行ファイルは同梱していません。

## ライセンス

[PHOTON Rebuilt Noncommercial No-Fee License](LICENSE) は、このプロジェクト独自の実装に適用されます。非商用かつ無償の利用には期間・規模の上限がありません。原論文のPHOTON技術、llama.cpp、モデル重みにはそれぞれの条件が適用されます。

[富士通によるPHOTONの論文紹介](https://global.fujitsu/ja-jp/technology/research/article/topics/202606-photon-architecture) · [PHOTON原論文（ACL 2026）](https://aclanthology.org/2026.acl-long.1778/)
