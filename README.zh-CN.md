# llm-asm-rk3588

[English](README.md) · [Русский](README.ru.md) · **简体中文**

用纯汇编编写的大语言模型引擎，主要面向 Rockchip RK3588：处理提示词时同时使用芯片的三种处理器（Cortex-A76 核心、Mali-G610 GPU 和 NPU），并在 32 GB 的 CM3588 开发板上运行 Qwen4-35B-A3B。引擎不含 C、不依赖 libc，也不使用厂商的闭源库：它直接与 GPU 和 NPU 的内核驱动通信，GPU 的计算内核同样用其汇编语言编写。配套工具（模型导出、HTTP 服务器、检查）使用 Python。

## 文档

文档见 [aarch64/README.zh-CN.md](aarch64/README.zh-CN.md)：测量结果、各部分的工作原理、选项、服务器以及如何复现测量。

## 支持的模型与功能

- 采用 Gated DeltaNet 的混合专家模型 Qwen4-35B-A3B 和 Qwen3.6-35B-A3B 可直接使用各自的 GGUF 在 AArch64 上运行（[Qwen4](aarch64/README.zh-CN.md#qwen4-35b-a3b-超连接与-n-gram-表)、[Qwen3.6](aarch64/README.zh-CN.md#qwen36-35b-a3b-与-gated-deltanet)）：在 CM3588（32 GB）上芯片的三种处理器一起读取 Qwen4 约 1,300 至 1,800 个 token 的问题，每秒 161 个 token，读取 4,000 至 8,000 个 token 的文档，每秒 139 个，而 llama.cpp 在四个 A76 上每秒只读取 8–12 个；使用模型自带 MTP 块的草稿且稠密行用 6 位时，俄语问题每秒生成 14.4 个 token，代码 19.1 个，而 llama.cpp 最高为 5.0 个。
- 混合专家模型 Qwen3-30B-A3B 可直接使用其 Q4_K_M GGUF 在 [AArch64](aarch64/README.zh-CN.md#qwen3-30b-a3b-混合专家模型) 上运行：在 CM3588 上借助 RK3588 的 NPU，提示词速度为每秒 51–54 个 token，是 Ollama 的 2.8–3.0 倍，生成最高每秒 10.1 个 token。
- LM head 独立的 Qwen3-8B，[使用 Q4_0](aarch64/README.zh-CN.md#qwen3-8b)：在 CM3588 的四个 A76 上每秒解码 5.2 个 token，比 llama.cpp 的 Q4_0 快 27%。
- 使用 Q8_0 以及 [4 位 Q4_0 和 Q4_K](aarch64/README.zh-CN.md#q4_0-与-q4_k-权重) 权重的稠密 Qwen3 模型：在四个 Cortex-A76 上解码比 Q8_0 最多快 61%；在一个和四个 A76 以及四个 A55 上，[Q4_K 的解码快于 llama.cpp 的 Q4_K](aarch64/README.zh-CN.md#q4_k-解码)，分别快 13%、11% 和 61%（Qwen3-0.6B）；其预填充在[四个 A76 上是 llama.cpp 的 1.9 倍](aarch64/README.zh-CN.md#a76-上的-q4_k-预填充)，在[四个 A55 上是 2.1 倍](aarch64/README.zh-CN.md#a55-上的-q4_k-预填充)。
- [LFM2-700M](aarch64/README.zh-CN.md#lfm2-700m)：支持批量预填充，附导出检查与参考对比。
- 通过 [`--kv f16`](aarch64/README.zh-CN.md#f16-的-k-与-v-缓存) 使用 f16 的 K 与 V 缓存：缓存内存减半，在四个 A76 或四个 A55 上 1732 个 token 之后解码快约 25%（单个 A76 慢 4%）；默认仍为 f32。
- 分词器对 Qwen3 和 LFM2-700M 给出[与 Hugging Face 分词器相同的 ID](aarch64/README.zh-CN.md#正确性)。

## 构建

在开发板上（AArch64 Linux），只需要 GNU binutils：

```bash
git clone https://github.com/MasterVVK/llm-asm-rk3588.git
cd llm-asm-rk3588
sh aarch64/build.sh
```

如何导出模型以及启动引擎或服务器：见 [aarch64/README.zh-CN.md](aarch64/README.zh-CN.md)。

## 目录结构

- `aarch64/`：引擎、GPU 着色器（`shaders/`）和测量结果（`results/`）
- `scripts/`：模型导出、HTTP 服务器 `serve.py`、GPU 内核的汇编器与检查
- `tests/`：引擎和服务器的检查

## 项目来源

本项目最初是 Alexey Fateev 的 [llm.asm](https://github.com/alesha-pro/llm.asm) 的分支，始于 2026 年 11 月 25 日的提交 48feccb，采用 MIT 许可证；完整历史保留在此。引擎起初是原项目 x86-64 引擎的移植，用 AArch64 汇编重新编写，至今仍读取其模型格式。`scripts/export_weights.py` 和 `scripts/verify_ref.py` 来自原项目，前者还包含其后来的量化代码（提交 cb3d23c，2026 年 12 月 3 日，同为 MIT）。LFM2-700M 的支持始于 [shad0wca7](https://github.com/shad0wca7) 在 x86-64 构建上的工作。文档中的“上游”即指原项目。与 x86-64 有关的内容不在这里：Ivy Bridge 引擎、裸机操作系统和 Mini-GPT 训练程序保留在[分支仓库](https://github.com/MasterVVK/llm.asm/tree/ports)中；测量记录里的 `ivybridge/...` 路径指那里的文件。

## 许可证

MIT，见 [LICENSE](LICENSE)。© 2026 MasterVVK；本项目所源自的原始作品 © 2026 Alexey Fateev。
