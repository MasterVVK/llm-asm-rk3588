# llm-asm-rk3588

**English** · [Русский](README.ru.md) · [简体中文](README.zh-CN.md)

An engine for large language models in pure assembly, for the Rockchip RK3588 first of all: it reads prompts with all three of the chip's processors (the Cortex-A76 cores, the Mali-G610 GPU and the NPU) and runs Qwen4-35B-A3B on a CM3588 board with 32 GB. The engine has no C, no libc and none of the vendor's closed libraries: it talks to the kernel's drivers of the GPU and the NPU itself, and the GPU's kernels are written in its own assembly language, too. The tools around it (export of models, the HTTP server, checks) are in Python.

## Documentation

- **AArch64 (RK3588, Cortex-A76 and Cortex-A55)**: [aarch64/README.md](aarch64/README.md)
- **x86-64 without AVX2 and FMA (Ivy Bridge and newer)**: [ivybridge/README.md](ivybridge/README.md)

## What it runs

- Qwen4-35B-A3B and Qwen3.6-35B-A3B, mixtures of experts with Gated DeltaNet, on AArch64 from their GGUFs ([Qwen4](aarch64/README.md#qwen4-35b-a3b-hyper-connections-and-n-gram-tables), [Qwen3.6](aarch64/README.md#qwen36-35b-a3b-gated-deltanet)): on the CM3588 (32 GB) Qwen4's prompts of 34 to 556 tokens run at 37–109 tokens/s with the RK3588's NPU and a document of 19,750 tokens at 99; with drafts from the model's own MTP block and its dense rows in 6 bits it decodes at 14.4 tokens/s on a Russian question and at 19.1 on code, where llama.cpp reaches 5.0 on the four A76.
- Qwen3-30B-A3B, a mixture of experts, [on AArch64](aarch64/README.md#qwen3-30b-a3b-a-mixture-of-experts) from its Q4_K_M GGUF: on the CM3588 the prompt runs at 51–54 tokens/s with the RK3588's NPU, 2.8–3.0 times as fast as Ollama, and decode at up to 10.1 tokens/s.
- Qwen3-8B, whose LM head is separate, in upstream's format [on Ivy Bridge](ivybridge/README.md#qwen3-8b) and [on AArch64](aarch64/README.md#qwen3-8b): the same files as upstream's exporter; with Q4_0 it decodes 8.7 tokens/s on 16 threads of the Xeon and 5.2 on the four A76 of the CM3588, 17% and 27% faster than llama.cpp's Q4_0.
- 4-bit Q4_0 and Q4_K weights in upstream's `.asmbin` v4 format, for which upstream has AVX2 kernels only, [on Ivy Bridge](ivybridge/README.md#q4_0-and-q4_k-weights) and [on AArch64](aarch64/README.md#q4_0-and-q4_k-weights): the same files as upstream's exporter, decode up to 62% faster than with Q8_0 on x86-64 and up to 61% on four Cortex-A76; [Q4_K decodes faster than llama.cpp's Q4_K](aarch64/README.md#q4_k-decode) on one and four A76 and on four A55 of the CM3588, by 13%, 11% and 61% (Qwen3-0.6B), and prefills [1.9 times as fast on four A76](aarch64/README.md#q4_k-prefill-on-the-a76) and [2.1 times as fast on four A55](aarch64/README.md#q4_k-prefill-on-the-a55).
- Native LFM2-700M support [on Ivy Bridge](ivybridge/LFM2.md) and [on AArch64](aarch64/README.md#lfm2-700m): Linux CLI with batched prefill on both, with export and reference checks.
- An f16 K and V cache with `--kv f16` [on Ivy Bridge](ivybridge/README.md#f16-k-and-v-cache) and [on AArch64](aarch64/README.md#f16-k-and-v-cache): half the cache memory and faster decode on long contexts (45–61% after 4000–8000 tokens on the Xeon, about 25% after 1732 on four A76 or four A55; one A76 stays 4% slower); f32 stays the default.
- [The tokenizer gives the IDs of the Hugging Face tokenizer](ivybridge/README.md#tokenizer) for Qwen3 and LFM2-700M on x86-64 and AArch64: added tokens, the NFC normalizer of Qwen3 and the pre-tokenizer split of `tokenizer.json` before BPE.

## Build

On the board, with GNU binutils only:

```bash
git clone https://github.com/MasterVVK/llm-asm-rk3588.git
cd llm-asm-rk3588
sh aarch64/build.sh
```

On x86-64, with `nasm` and binutils:

```bash
make all
```

The export of models, the options and the server are described in the two documents above.

## What is where

- `aarch64/`: the engine for AArch64, its shaders for the GPU (`shaders/`), its measurements (`results/`)
- `ivybridge/`: the documents, checks and measurements of the x86-64 build
- `01-qwen3-inference/`, `shared/`: the sources of the x86-64 build
- `scripts/`: export of models, the HTTP server `serve.py`, assembler and checks of the GPU's kernels
- `tests/`: checks of the engine and of the server

## Where it comes from

The project began as a fork of [llm.asm](https://github.com/alesha-pro/llm.asm) by Alexey Fateev, at commit 48feccb of 25 November 2026, under the MIT licence; its whole history is kept here. The engine for AArch64 was written anew after that; the x86-64 build is a port of the original one. Of the original's later work it has the quantization of `scripts/export_weights.py --quant` (commit cb3d23c, 3 December 2026, MIT) and nothing else. LFM2-700M was first brought to the x86-64 build by [shad0wca7](https://github.com/shad0wca7). In these documents "upstream" means it. The original's bare-metal OS, which was ported as well, and its Mini-GPT trainer are not here: they are in [the fork](https://github.com/MasterVVK/llm.asm/tree/ports).

## License

MIT, see [LICENSE](LICENSE). The original work is © 2026 Alexey Fateev; the LFM2-700M part began with shad0wca7's work.
