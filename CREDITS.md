# Credits / クレジット / 致谢

## Original research / 原研究 / 原始研究

PHOTON Rebuilt is an independent, unofficial implementation based on the [PHOTON paper by Yuma Ichikawa and coauthors](https://aclanthology.org/2026.acl-long.1778/). Thank you to the authors and the Fujitsu research team.

PHOTON Rebuiltは、市川佑馬博士らの[論文](https://aclanthology.org/2026.acl-long.1778/)を参考にした非公式の独自実装です。論文著者の皆さまと、富士通の研究チームに感謝します。

PHOTON Rebuilt 是参考[市川佑馬博士等人的论文](https://aclanthology.org/2026.acl-long.1778/)完成的非官方独立实现。感谢论文作者与富士通研究团队。

## Community contributions / コミュニティの貢献 / 社区贡献


- [@chriskzy](https://github.com/chriskzy), [PR #29](https://github.com/kiyo2010/Fujitsu-Kozuchi-PHOTON-Rebuilt-Ver/pull/29): Audit native calibration with the serving prefix policy. / 運用時のプレフィル条件でネイティブ校正を検証。 / 按服务端前缀策略验证原生校准。
- [@Quantum-Quasar](https://github.com/Quantum-Quasar), [PR #34](https://github.com/kiyo2010/Fujitsu-Kozuchi-PHOTON-Rebuilt-Ver/pull/34): Add warm-cache receipts and opt-in full verification. / 展開済みキャッシュの軽量確認と任意の全量照合。 / 增加缓存快速校验及可选全量验证。
- [@Quantum-Quasar](https://github.com/Quantum-Quasar), [PR #35](https://github.com/kiyo2010/Fujitsu-Kozuchi-PHOTON-Rebuilt-Ver/pull/35): Optimize native C++ inference paths. / C++推論の処理を最適化。 / 优化 C++ 推理路径。
- [@Quantum-Quasar](https://github.com/Quantum-Quasar), [PR #36](https://github.com/kiyo2010/Fujitsu-Kozuchi-PHOTON-Rebuilt-Ver/pull/36): Reduce redundant calculations in ICAE and MTP training. / ICAE・MTP学習の重複計算を削減。 / 减少 ICAE 和 MTP 训练中的重复计算。
- [@Quantum-Quasar](https://github.com/Quantum-Quasar), [PR #37](https://github.com/kiyo2010/Fujitsu-Kozuchi-PHOTON-Rebuilt-Ver/pull/37): Add optional SiLU and multi-head salience pooling. / SiLUと複数ヘッドの集約を任意で追加。 / 增加可选的 SiLU 和多头显著性汇聚。
- [@Quantum-Quasar](https://github.com/Quantum-Quasar), [PR #38](https://github.com/kiyo2010/Fujitsu-Kozuchi-PHOTON-Rebuilt-Ver/pull/38): Cache and deduplicate adapter evaluation and training. / Adapter評価・学習の再計算を削減。 / 减少 Adapter 评估与训练中的重复计算。
- [@Quantum-Quasar](https://github.com/Quantum-Quasar), [PR #39](https://github.com/kiyo2010/Fujitsu-Kozuchi-PHOTON-Rebuilt-Ver/pull/39): Cache MTP projection and expose backend-gated row splitting. / MTP投影を再利用し、対応バックエンド向けrow分割を追加。 / 复用 MTP 投影，并为兼容后端提供行切分。
- [@Quantum-Quasar](https://github.com/Quantum-Quasar), [PR #40](https://github.com/kiyo2010/Fujitsu-Kozuchi-PHOTON-Rebuilt-Ver/pull/40): Optimize PromptRecall and add optional Q8 KV in HierGen. / PromptRecallを最適化し、HierGenに任意のQ8 KVを追加。 / 优化 PromptRecall，在 HierGen 中加入可选 Q8 KV。

- [@Nicolas0315](https://github.com/Nicolas0315), [PR #1](https://github.com/kiyo2010/Fujitsu-Kozuchi-PHOTON-Rebuilt-Ver/pull/1): fixed a smoke-test failure when the temporary directory is accessed through a symbolic link.
  - 一時ディレクトリをシンボリックリンク経由で使うとスモークテストが失敗する問題を修正。
  - 修复了通过符号链接访问临时目录时冒烟测试失败的问题。

- [@Nicolas0315](https://github.com/Nicolas0315), [PR #2](https://github.com/kiyo2010/Fujitsu-Kozuchi-PHOTON-Rebuilt-Ver/pull/2): Apple Silicon CPU build and setup instructions. / Apple Silicon向けCPUビルドと導入手順。 / Apple Silicon CPU 构建及安装说明。
- [@Nicolas0315](https://github.com/Nicolas0315), [PR #3](https://github.com/kiyo2010/Fujitsu-Kozuchi-PHOTON-Rebuilt-Ver/pull/3): token-budget-aware automatic calibration samples. / トークン上限に収まる自動校正サンプル。 / 自动调整校准样本以适应令牌上限。
- [@Nicolas0315](https://github.com/Nicolas0315), [PR #4](https://github.com/kiyo2010/Fujitsu-Kozuchi-PHOTON-Rebuilt-Ver/pull/4): paired reading diagnostic for the base GGUF and HierGen. / 元GGUFとHierGenを比較する読解診断。 / 比较原始 GGUF 和 HierGen 的阅读诊断。
- [@yuuna](https://github.com/yuuna), [PR #5](https://github.com/kiyo2010/Fujitsu-Kozuchi-PHOTON-Rebuilt-Ver/pull/5): Windows ARM64 builds and Vulkan inference. / Windows ARM64ビルドとVulkan推論。 / Windows ARM64 构建与 Vulkan 推理。
- [@Nicolas0315](https://github.com/Nicolas0315), [PR #6](https://github.com/kiyo2010/Fujitsu-Kozuchi-PHOTON-Rebuilt-Ver/pull/6): diagnostic for early termination at the 64-token boundary. / 64トークン境界での早期終了の診断。 / 64 token 边界提前结束的诊断。
- [@chriskzy](https://github.com/chriskzy), [PR #8](https://github.com/kiyo2010/Fujitsu-Kozuchi-PHOTON-Rebuilt-Ver/pull/8): documented the native GGUF compatibility check. / ネイティブGGUFの事前互換性チェック手順を追記。 / 补充原生 GGUF 兼容性预检查说明。
- [@chriskzy](https://github.com/chriskzy), [PR #9](https://github.com/kiyo2010/Fujitsu-Kozuchi-PHOTON-Rebuilt-Ver/pull/9): added opt-in Metal builds for Apple Silicon. / Apple Siliconで任意のMetalビルドに対応。 / 为 Apple Silicon 新增可选的 Metal 构建。
- [@ichikura10](https://github.com/ichikura10), [PR #11](https://github.com/kiyo2010/Fujitsu-Kozuchi-PHOTON-Rebuilt-Ver/pull/11): CUDA multi-GPU model placement and device-selection controls (α1.2). / CUDAの複数GPUへのモデル配置と使用デバイスの指定（α1.2）。 / CUDA 多 GPU 模型分配与设备选择（α1.2）。
- [@TKY-27](https://github.com/TKY-27), [PR #12](https://github.com/kiyo2010/Fujitsu-Kozuchi-PHOTON-Rebuilt-Ver/pull/12): reduced HierGen output-buffer reservations and added regression coverage. / HierGenの出力バッファ確保量を削減し、回帰テストを追加。 / 减少 HierGen 输出缓冲区的预留量，并补充回归测试。
- [@jraw95](https://github.com/jraw95), [PR #13](https://github.com/kiyo2010/Fujitsu-Kozuchi-PHOTON-Rebuilt-Ver/pull/13): improved sidecar calibration with teacher-KL supervision, gain search, and validation rollback. / 教師モデルとのKL損失、ゲイン探索、検証結果に基づく巻き戻しで階層重みの校正を改善。 / 通过教师模型 KL 监督、增益搜索和基于验证结果的回退改进层级权重校准。

- [@jraw95](https://github.com/jraw95), [PR #14](https://github.com/kiyo2010/Fujitsu-Kozuchi-PHOTON-Rebuilt-Ver/pull/14): fixed retrieval-window tail coverage and expanded chat-format handling. / 検索窓の末尾を拾うように修正し、対応チャット形式を拡大。 / 修复检索窗口末尾覆盖并扩展聊天格式支持。
- [@jraw95](https://github.com/jraw95), [PR #15](https://github.com/kiyo2010/Fujitsu-Kozuchi-PHOTON-Rebuilt-Ver/pull/15): implemented optional in-block MTP verification. / ブロック内MTP検証を任意機能として実装。 / 实现可选的块内 MTP 验证。

- [@yuuna](https://github.com/yuuna), [PR #17](https://github.com/kiyo2010/Fujitsu-Kozuchi-PHOTON-Rebuilt-Ver/pull/17): added Windows CUDA builds and verified inference on Windows ARM64. / WindowsのCUDAビルドを追加し、Windows ARM64で推論を確認。 / 新增 Windows CUDA 构建并验证 Windows ARM64 推理。

- [@05yuki](https://github.com/05yuki), [PR #18](https://github.com/kiyo2010/Fujitsu-Kozuchi-PHOTON-Rebuilt-Ver/pull/18): improved compressed reading, retrieval, and calibration safeguards for non-Inkling models (α1.2). / 非Inklingモデルの圧縮後の読解・検索・校正時の安全策を改善（α1.2）。 / 改进非 Inkling 模型压缩后的阅读、检索和校准保护机制（α1.2）。
- [@VulkanLab2026](https://github.com/VulkanLab2026), [PR #19](https://github.com/kiyo2010/Fujitsu-Kozuchi-PHOTON-Rebuilt-Ver/pull/19): fixed M-RoPE text positions and added a compatibility regression test (α1.2). / M-RoPEのテキスト位置を修正し、互換性の回帰テストを追加（α1.2）。 / 修正 M-RoPE 文本位置并添加兼容性回归测试（α1.2）。

- [@YoneRai12](https://github.com/YoneRai12), [PR #22](https://github.com/kiyo2010/Fujitsu-Kozuchi-PHOTON-Rebuilt-Ver/pull/22): reduced memory use in optional MTP calibration and added equivalence tests (α1.2.1). / オプションのMTP校正のメモリ使用量を削減し、等価性テストを追加（α1.2.1）。 / 减少可选 MTP 校准的内存占用，并添加等价性测试（α1.2.1）。

- [@shogo-kawahara](https://github.com/shogo-kawahara), [PR #23](https://github.com/kiyo2010/Fujitsu-Kozuchi-PHOTON-Rebuilt-Ver/pull/23): documented a successful CUDA build and short generation on Linux ARM64 with NVIDIA GB10. / Linux ARM64のNVIDIA GB10でCUDAビルドと短文生成を確認し、手順を追記。 / 记录了在 Linux ARM64 的 NVIDIA GB10 上成功构建 CUDA 后端并生成短文本的过程。

- [@rinderdragon0823](https://github.com/rinderdragon0823), [PR #25](https://github.com/kiyo2010/Fujitsu-Kozuchi-PHOTON-Rebuilt-Ver/pull/25): vectorized training-sample packing for optional MTP calibration. / オプションのMTP校正で学習サンプルを一括処理。 / 对可选 MTP 校准的训练样本打包进行向量化。

- [@toshi333a](https://github.com/toshi333a), [PR #26](https://github.com/kiyo2010/Fujitsu-Kozuchi-PHOTON-Rebuilt-Ver/pull/26): experimental PHOTON-Adapter, HPC mock/dry-run tooling, and staged validation notes. / 実験用PHOTON-Adapter、HPCの模擬実行・ドライラン、段階的な検証手順。 / 实验性 PHOTON-Adapter、HPC 模拟与试运行工具及分阶段验证说明。
- [@chriskzy](https://github.com/chriskzy), [PR #27](https://github.com/kiyo2010/Fujitsu-Kozuchi-PHOTON-Rebuilt-Ver/pull/27): restored strict C++17 build compatibility in HierGen. / HierGenの厳格なC++17ビルド互換性を修正。 / 修复 HierGen 在严格 C++17 模式下的构建兼容性。
- [@chriskzy](https://github.com/chriskzy), [PR #30](https://github.com/kiyo2010/Fujitsu-Kozuchi-PHOTON-Rebuilt-Ver/pull/30): Honor terminal «only» in selected headings without increasing recall tokens or bytes. / 見出し末尾の only を考慮し、復元トークン数・バイト数を増やさず除外を反映。 / 处理标题末尾的 only，并保持恢复的 token 数和字节数不增加。
- [@chriskzy](https://github.com/chriskzy), [PR #31](https://github.com/kiyo2010/Fujitsu-Kozuchi-PHOTON-Rebuilt-Ver/pull/31): Preserve bounded instructions when punctuation and the final newline share a token. / 句読点と末尾改行が同一トークンのときも、上限内の指示を保持。 / 标点与末尾换行合为同一 token 时，在原预算内保留指令。
- [@chriskzy](https://github.com/chriskzy), [PR #32](https://github.com/kiyo2010/Fujitsu-Kozuchi-PHOTON-Rebuilt-Ver/pull/32): Bridge only archived records that cross the cutoff, retaining record exclusions. / 圧縮境界をまたぐ記録だけを連結し、除外判定を維持。 / 仅桥接跨越截断边界的记录，并保留排除判断。
- [@chriskzy](https://github.com/chriskzy), [PR #33](https://github.com/kiyo2010/Fujitsu-Kozuchi-PHOTON-Rebuilt-Ver/pull/33): Match structured reference IDs at full identifier boundaries. / 構造化された参照IDの識別子境界を確認し、部分一致による誤認を防止。 / 在完整标识符边界匹配结构化引用 ID，避免子串误匹配。

## 改善に使用した資料 / References used for improvements / 改进参考资料

- [ゆいまる：PHOTON Rebuiltの変換器とShino Engineの解説（note）](https://note.com/humble_bobcat51/n/nfeee25dcf05b)
- [@eiho_tsukuyomi（X）](https://x.com/eiho_tsukuyomi/status/2129924696108110016)

[All pull requests / プルリクエスト一覧 / 所有拉取请求](https://github.com/kiyo2010/Fujitsu-Kozuchi-PHOTON-Rebuilt-Ver/pulls) · [Changelog / 更新履歴 / 更新日志](CHANGELOG.md)
