# llm-asm-rk3588

[English](README.md) · [Русский](README.ru.md) · **简体中文**

用纯汇编编写的大语言模型引擎，主要面向 Rockchip RK3588：处理提示词时同时使用芯片的三种处理器（Cortex-A76 核心、Mali-G610 GPU 和 NPU），并在 32 GB 的 CM3588 开发板上运行 Qwen4-35B-A3B。引擎不含 C、不依赖 libc，也不使用厂商的闭源库：它直接与 GPU 和 NPU 的内核驱动通信，GPU 的计算内核同样用其汇编语言编写。配套工具（模型导出、HTTP 服务器、检查）使用 Python。

## 文档

- **AArch64（RK3588，Cortex-A76 与 Cortex-A55）**：[aarch64/README.zh-CN.md](aarch64/README.zh-CN.md)
- **不支持 AVX2 和 FMA 的 x86-64（Ivy Bridge 及更新）**：[ivybridge/README.zh-CN.md](ivybridge/README.zh-CN.md)

## 支持的模型与功能

- 采用 Gated DeltaNet 的混合专家模型 Qwen4-35B-A3B 和 Qwen3.6-35B-A3B 可直接使用各自的 GGUF 在 AArch64 上运行（[Qwen4](aarch64/README.zh-CN.md#qwen4-35b-a3b-超连接与-n-gram-表)、[Qwen3.6](aarch64/README.zh-CN.md#qwen36-35b-a3b-与-gated-deltanet)）：在 CM3588（32 GB）上借助 RK3588 的 NPU，Qwen4 的 34 到 556 个 token 的提示词为每秒 37–109 个 token，19,750 个 token 的文档为每秒 99 个；使用模型自带 MTP 块的草稿且稠密行用 6 位时，俄语问题每秒生成 14.4 个 token，代码 19.1 个，而 llama.cpp 在四个 A76 上最高为 5.0 个。
- 混合专家模型 Qwen3-30B-A3B 可直接使用其 Q4_K_M GGUF 在 [AArch64](aarch64/README.zh-CN.md#qwen3-30b-a3b-混合专家模型) 上运行：在 CM3588 上借助 RK3588 的 NPU，提示词速度为每秒 51–54 个 token，是 Ollama 的 2.8–3.0 倍，生成最高每秒 10.1 个 token。
- LM head 独立的 Qwen3-8B（上游格式）可在 [Ivy Bridge](ivybridge/README.zh-CN.md#qwen3-8b) 和 [AArch64](aarch64/README.zh-CN.md#qwen3-8b) 上运行：与上游导出器生成的文件相同；使用 Q4_0 时在 Xeon 的 16 个线程上每秒解码 8.7 个 token，在 CM3588 的四个 A76 上为 5.2 个，分别比 llama.cpp 的 Q4_0 快 17% 和 27%。
- 上游 `.asmbin` v4 格式的 4 位 Q4_0 和 Q4_K 权重（上游只有 AVX2 内核）现在可在 [Ivy Bridge](ivybridge/README.zh-CN.md#q4_0-与-q4_k-权重) 和 [AArch64](aarch64/README.zh-CN.md#q4_0-与-q4_k-权重) 上运行：与上游导出器生成的文件相同，解码在 x86-64 上比 Q8_0 最多快 62%，在四个 Cortex-A76 上最多快 61%；在 CM3588 的一个和四个 A76 以及四个 A55 上，[Q4_K 的解码快于 llama.cpp 的 Q4_K](aarch64/README.zh-CN.md#q4_k-解码)，分别快 13%、11% 和 61%（Qwen3-0.6B）；其预填充在[四个 A76 上是 llama.cpp 的 1.9 倍](aarch64/README.zh-CN.md#a76-上的-q4_k-预填充)，在[四个 A55 上是 2.1 倍](aarch64/README.zh-CN.md#a55-上的-q4_k-预填充)。
- 在 Ivy Bridge 和 [AArch64](aarch64/README.zh-CN.md#lfm2-700m) 上原生支持 LFM2-700M：两种架构都有支持批量预填充的 Linux 命令行版本，附导出检查与参考对比。
- 通过 `--kv f16` 使用 f16 的 K 与 V 缓存，[Ivy Bridge](ivybridge/README.zh-CN.md#f16-的-k-与-v-缓存) 和 [AArch64](aarch64/README.zh-CN.md#f16-的-k-与-v-缓存) 均支持：缓存内存减半，长上下文生成更快（Xeon 上 4000–8000 个 token 之后快 45–61%，四个 A76 或四个 A55 上 1732 个之后快约 25%；单个 A76 慢 4%）；默认仍为 f32。
- [分词器给出与 Hugging Face 分词器相同的 ID](ivybridge/README.zh-CN.md#分词器)，适用于 x86-64 和 AArch64 上的 Qwen3 与 LFM2-700M：在 BPE 之前处理添加的 token、Qwen3 的 NFC 规范化和 `tokenizer.json` 的预分词。

## 构建

在开发板上，只需要 GNU binutils：

```bash
git clone https://github.com/MasterVVK/llm-asm-rk3588.git
cd llm-asm-rk3588
sh aarch64/build.sh
```

在 x86-64 上，需要 `nasm` 和 binutils：

```bash
make all
```

模型导出、选项和服务器的说明见上面两份文档。

## 目录结构

- `aarch64/`：AArch64 引擎、GPU 着色器（`shaders/`）和测量结果（`results/`）
- `ivybridge/`：x86-64 构建的文档、检查和测量结果
- `01-qwen3-inference/`, `shared/`：x86-64 构建的源码
- `scripts/`：模型导出、HTTP 服务器 `serve.py`、GPU 内核的汇编器与检查
- `tests/`：引擎和服务器的检查

## 项目来源

本项目最初是 Alexey Fateev 的 [llm.asm](https://github.com/alesha-pro/llm.asm) 的分支，始于 2026 年 11 月 25 日的提交 48feccb，采用 MIT 许可证；完整历史保留在此。此后 AArch64 引擎为重新编写，x86-64 构建则移植自原项目。原项目后来的工作中，这里只采用了 `scripts/export_weights.py --quant` 的量化代码（提交 cb3d23c，2026 年 12 月 3 日，MIT）。x86-64 构建对 LFM2-700M 的支持最初由 [shad0wca7](https://github.com/shad0wca7) 完成。文档中的“上游”即指原项目。原项目的裸机操作系统（也曾移植）和 Mini-GPT 训练程序不在这里，它们保留在[分支仓库](https://github.com/MasterVVK/llm.asm/tree/ports)中。

## 许可证

MIT，见 [LICENSE](LICENSE)。原始作品 © 2026 Alexey Fateev；LFM2-700M 部分始于 shad0wca7 的工作。
