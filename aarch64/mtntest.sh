#!/bin/sh
# mtntest: mtpn.s against mtp_kv_batch under qemu-aarch64 (mtntest.s), after
# build.sh. npu.o's npu_mm_run gives way to the test's software NPU, and the
# locals of npu.o and qsa.o that it sets become global, in copies of the two.
#   sh build.sh && sh mtntest.sh [threads]
set -e
cd "$(dirname "$0")"
OUT=../build/aarch64
T=../build/mtntest
mkdir -p "$T"
OC=${OBJCOPY:-objcopy}
as -o "$T/mtntest.o" mtntest.s
for f in "$OUT"/*.o; do
    case "$f" in
    */npu.o) $OC --redefine-sym npu_mm_run=npu_mm_run_hw \
             --globalize-symbol=npu_st_s --globalize-symbol=npu_bufs \
             --globalize-symbol=npu_wbufs --globalize-symbol=npu_up_s \
             --globalize-symbol=npu_kinds --globalize-symbol=npu_kinds_r \
             "$f" "$T/npu.o" ;;
    */qsa.o) $OC --globalize-symbol=qsa_kb "$f" "$T/qsa.o" ;;
    *) cp "$f" "$T/" ;;
    esac
done
ld -static --gc-sections -z noexecstack -e mtn_test -o ../build/mtntest-arm64 "$T"/*.o
${QEMU:-qemu-aarch64} ../build/mtntest-arm64 "${1:-4}"
${QEMU:-qemu-aarch64} ../build/mtntest-arm64 "${1:-4}" q5
