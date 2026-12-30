# llm-asm-rk3588

**English** · [Русский](README.ru.md) · [简体中文](README.zh-CN.md)

An engine for large language models in pure assembly, for the Rockchip RK3588 first of all: it reads prompts with all three of the chip's processors (the Cortex-A76 cores, the Mali-G610 GPU and the NPU) and runs Qwen4-35B-A3B on a CM3588 board with 32 GB. The engine has no C, no libc and none of the vendor's closed libraries: it talks to the kernel's drivers of the GPU and the NPU itself, and the GPU's kernels are written in its own assembly language, too. The tools around it (export of models, the HTTP server, checks) are in Python.

## Documentation

The documentation is in [aarch64/README.md](aarch64/README.md): the results, how each part works, the options, the server, how to repeat the measurements.

## What it runs

- Qwen4-35B-A3B and Qwen3.6-35B-A3B, mixtures of experts with Gated DeltaNet, on AArch64 from their GGUFs ([Qwen4](aarch64/README.md#qwen4-35b-a3b-hyper-connections-and-n-gram-tables), [Qwen3.6](aarch64/README.md#qwen36-35b-a3b-gated-deltanet)): on the CM3588 (32 GB) the chip's three processors together read Qwen4's questions of about 1,300 to 1,800 tokens at 161 tokens/s and documents of 4,000 to 8,000 at 139, while llama.cpp on the four A76 reads at 8–12; with drafts from the model's own MTP block and its dense rows in 6 bits it decodes at 14.4 tokens/s on a Russian question and at 19.1 on code, where llama.cpp reaches 5.0.
- Qwen3-30B-A3B, a mixture of experts, [on AArch64](aarch64/README.md#qwen3-30b-a3b-a-mixture-of-experts) from its Q4_K_M GGUF: on the CM3588 the prompt runs at 51–54 tokens/s with the RK3588's NPU, 2.8–3.0 times as fast as Ollama, and decode at up to 10.1 tokens/s.
- Qwen3-8B, whose LM head is separate, [with Q4_0](aarch64/README.md#qwen3-8b): 5.2 tokens/s of decode on the four A76 of the CM3588, 27% faster than llama.cpp's Q4_0.
- Dense Qwen3 models with Q8_0 weights and with [4-bit Q4_0 and Q4_K](aarch64/README.md#q4_0-and-q4_k-weights): decode up to 61% faster than with Q8_0 on four Cortex-A76; [Q4_K decodes faster than llama.cpp's Q4_K](aarch64/README.md#q4_k-decode) on one and four A76 and on four A55, by 13%, 11% and 61% (Qwen3-0.6B), and prefills [1.9 times as fast on four A76](aarch64/README.md#q4_k-prefill-on-the-a76) and [2.1 times as fast on four A55](aarch64/README.md#q4_k-prefill-on-the-a55).
- [LFM2-700M](aarch64/README.md#lfm2-700m), with prompts processed in batches, export and reference checks.
- An f16 K and V cache with [`--kv f16`](aarch64/README.md#f16-k-and-v-cache): half the cache memory and decode about 25% faster after 1732 tokens on four A76 or four A55 (one A76 is 4% slower); f32 stays the default.
- A tokenizer that gives [the IDs of the Hugging Face tokenizer](aarch64/README.md#correctness) for Qwen3 and LFM2-700M.

## Build

On the board (AArch64 Linux), with GNU binutils only:

```bash
git clone https://github.com/MasterVVK/llm-asm-rk3588.git
cd llm-asm-rk3588
sh aarch64/build.sh
```

How to export a model and start the engine or the server: [aarch64/README.md](aarch64/README.md).

## What is where

- `aarch64/`: the engine, its shaders for the GPU (`shaders/`), its measurements (`results/`)
- `scripts/`: export of models, the HTTP server `serve.py`, assembler and checks of the GPU's kernels
- `tests/`: checks of the engine and of the server

## Where it comes from

The project began as a fork of [llm.asm](https://github.com/alesha-pro/llm.asm) by Alexey Fateev, at commit 48feccb of 25 November 2026, under the MIT licence; its whole history is kept here. The engine started as a port of the original's x86-64 one, written anew in AArch64 assembly, and still reads its model format. `scripts/export_weights.py` and `scripts/verify_ref.py` come from the original, the first with its later quantization (commit cb3d23c, 3 December 2026, MIT as well). LFM2-700M was first brought to the x86-64 build by [shad0wca7](https://github.com/shad0wca7). In these documents "upstream" means the original project. What is for x86-64 is not here: the engine for Ivy Bridge, the bare-metal OS and the Mini-GPT trainer stay in [the fork](https://github.com/MasterVVK/llm.asm/tree/ports); paths `ivybridge/...` in the records of measurements mean files there.

## License

MIT, see [LICENSE](LICENSE). © 2026 MasterVVK; the original work this project grew from is © 2026 Alexey Fateev.
