#!/bin/sh
# Build the AArch64 port natively (GNU as + ld, no C, no libc).
# ASFLAGS: more options for as (tests/run_all.sh: --defsym ROWS_ZERO=1, see main.s).
set -e
cd "$(dirname "$0")"
OUT=../build/aarch64
mkdir -p "$OUT"
for f in sys math matmul matmulq4 matmuliq matmulq6 matmulq60 matmulxn matmulgn bf16 threads tokenizer lfm2 moe q35 q4 qsa mtp mtpn heads sample script talks tkfile rest attnpass attnh nattn nahot transformer npu npux flow early wave joint gpu gpux gxtile gxdnh gxsplit gxdirect gxattn main gxdnc gxdn; do
    as $ASFLAGS -o "$OUT/$f.o" "$f.s"
done
ld -static --gc-sections -s -z noexecstack -o ../build/asm-llm-arm64 "$OUT"/*.o
ls -l ../build/asm-llm-arm64
