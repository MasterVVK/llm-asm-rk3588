#!/bin/sh
# run_all.sh [--quick] [--jobs N] [--only "NAME .."] [--keep DIR] [--port P] [--fail-fast]: builds the engine, makes small models with
# random weights (tests/tiny_model.py) in a temporary directory and runs the tests of tests/ and
# aarch64/mtntest.sh on them, as many beside each other as the machine has cores (--jobs). One line a test:
# ok or FAIL, its name, its seconds. The output of a test that fails stays (in DIR, or the directory that the
# last line names); the status is 1 if one failed. The servers of the tests listen at 127.0.0.1, ports P + 1 .. P + 4
# (18300; another one for a second run at the same time). --fail-fast: no test is begun after one has failed.
#
# Needs: sh, python3 with numpy, GNU as, ld and objcopy for AArch64 (as, ld, objcopy on an ARM machine,
# aarch64-linux-gnu-* elsewhere) and, on other machines than ARM, qemu-aarch64 or qemu-aarch64-static
# ($QEMU names another one). The NPU and the GPU of the board are not used: no test gives the engine their options.
#
# --quick: for the emulator: fewer requests, two layers where a test compares one engine with another, every
# 16th text of the tokenizer's corpus, no soak, a build with shorter parts of a long prompt for serve_cut.
set -u
ROOT=$(cd "$(dirname "$0")/.." && pwd)
if [ "${1:-}" = --ple ]; then
    # run_all.sh --ple ENGINE MODEL THREADS (a test of the list below): a model with the n-gram table answers, twice
    # with the same tokens, and with the MTP block's drafts with the same ones again
    A="$2 -m $3 --ple $3.ple -t $4 -c 256 --kv f16 --raw --print-tokens -n 6 -p"
    one=$($A "the sun is over the river" 2>"$3.err") || { cat "$3.err"; exit 1; }
    two=$($A "the sun is over the river" 2>/dev/null) || exit 1
    three=$($A "the sun is over the river" --mtp "$3.mtp" --mtp-spec 2>/dev/null) || exit 1
    echo "answers: [$one] [$two] [$three]"; grep TOKENS "$3.err"
    [ -n "$one" ] && [ "$one" = "$two" ] && [ "$one" = "$three" ]
    exit
fi
QUICK=0 JOBS= ONLY= KEEP= PORT=18300 FIRST=0
while [ $# -gt 0 ]; do
    case "$1" in
    --quick) QUICK=1 ;;
    --jobs) JOBS=$2; shift ;;
    --only) ONLY=$2; shift ;;
    --keep) KEEP=$2; shift ;;
    --port) PORT=$2; shift ;;
    --fail-fast) FIRST=1 ;;
    *) echo "usage: run_all.sh [--quick] [--jobs N] [--only \"NAME ..\"] [--keep DIR]" >&2; exit 2 ;;
    esac
    shift
done
CORES=$(getconf _NPROCESSORS_ONLN 2>/dev/null || echo 1)
[ -n "$JOBS" ] || JOBS=$CORES
W=$(mktemp -d "${TMPDIR:-/tmp}/asm-llm-tests.XXXXXX") || exit 1
[ -n "$KEEP" ] || KEEP=$W/failed
mkdir -p "$KEEP" "$W/bin" "$W/log"
T0=$(date +%s)

# the tools: on another machine than ARM the cross ones by their plain names, and the emulator
RUN=
if [ "$(uname -m)" != aarch64 ]; then
    for t in as ld objcopy; do
        command -v "aarch64-linux-gnu-$t" >/dev/null || { echo "run_all.sh: aarch64-linux-gnu-$t is missing (binutils-aarch64-linux-gnu)" >&2; exit 1; }
        printf '#!/bin/sh\nexec aarch64-linux-gnu-%s "$@"\n' "$t" > "$W/bin/$t"
        chmod +x "$W/bin/$t"
    done
    RUN=${QEMU:-$(command -v qemu-aarch64-static || command -v qemu-aarch64)}
    [ -n "$RUN" ] || { echo "run_all.sh: qemu-aarch64 is missing (qemu-user or qemu-user-static)" >&2; exit 1; }
    PATH=$W/bin:$PATH
fi
python3 -c "import numpy" 2>/dev/null || { echo "run_all.sh: python3 with numpy is missing" >&2; exit 1; }

echo "build: aarch64/build.sh"
sh "$ROOT/aarch64/build.sh" > "$W/log/build" 2>&1 || { cat "$W/log/build"; echo "FAIL  build"; exit 1; }
# the engine as one program, as scripts/serve.py wants it
printf '#!/bin/sh\nexec %s "%s" "$@"\n' "$RUN" "$ROOT/build/asm-llm-arm64" > "$W/engine"
chmod +x "$W/engine"
E=$W/engine

# Under an emulator the rows that the engine gives back to the system (main.s: rows_free_ab) may stay as they were:
# qemu-user 6.2 takes madvise for a hint, and a state that points at such rows goes unnoticed. With ROWS_ZERO zeros are
# written there, as a kernel leaves them: engine_zero for the tests of talks, of their states and of their files, and the
# build with short parts has it too. (On ARM itself both are the engine as it is built.)
ZERO=
EZ=$E
if [ -n "$RUN" ]; then
    ZERO="--defsym ROWS_ZERO=1"
    mkdir -p "$W/zero/aarch64" "$W/zero/build"
    cp "$ROOT"/aarch64/*.s "$ROOT/aarch64/build.sh" "$W/zero/aarch64/"
    ASFLAGS="$ZERO" sh "$W/zero/aarch64/build.sh" > "$W/log/build_zero" 2>&1 || { cat "$W/log/build_zero"; echo "FAIL  build (ROWS_ZERO)"; exit 1; }
    printf '#!/bin/sh\nexec %s "%s" "$@"\n' "$RUN" "$W/zero/build/asm-llm-arm64" > "$W/engine_zero"
    chmod +x "$W/engine_zero"
    EZ=$W/engine_zero
fi

if [ $QUICK = 1 ]; then
    # serve_cut wants a prompt of several parts of RUN_TOKENS (2048): a copy of the sources with parts of 256
    mkdir -p "$W/short/aarch64" "$W/short/build"
    cp "$ROOT"/aarch64/*.s "$ROOT/aarch64/build.sh" "$W/short/aarch64/"
    python3 - "$W/short/aarch64/constants.s" <<'EOF' || exit 1
import re, sys
s = open(sys.argv[1]).read()
t = re.sub(r"(\.equ RUN_TOKENS,\s+)2048", r"\g<1>256", s)
assert t != s
open(sys.argv[1], "w").write(t)
EOF
    ASFLAGS="$ZERO" sh "$W/short/aarch64/build.sh" > "$W/log/build_short" 2>&1 || { cat "$W/log/build_short"; echo "FAIL  build (RUN_TOKENS 256)"; exit 1; }
    printf '#!/bin/sh\nexec %s "%s" "$@"\n' "$RUN" "$W/short/build/asm-llm-arm64" > "$W/engine_short"
    chmod +x "$W/engine_short"
fi

echo "models: tests/tiny_model.py"
# o.asmbin: m2.asmbin with other weights, for files_bad.py's file of another model. k.asmbin: answers of any
# tokens that end by themselves, and ids_cyr, a text in Cyrillic with a few Latin words: with --keep-script the rules of
# aarch64/script.s are on in the answers beside others (m2.asmbin's few frequent tokens are the largest logit by far,
# and the option changes none of its answers: measured)
CYR="Почему небо голубое и откуда берётся цвет заката над рекой? Свет солнца проходит через воздух, и короткие волны рассеиваются сильнее длинных, поэтому днём мы видим синий цвет, а вечером красный. Море повторяет цвет неба, но вода сама поглощает красные лучи. В горах воздух чище, и небо кажется темнее. Зимой снег отражает почти весь свет, а летом трава и лес берут свою часть. Учёные называют это словом scattering, а закон носит имя Rayleigh. Если подняться выше облаков, небо станет почти чёрным, потому что там мало воздуха. Ночью мы видим звёзды, потому что свет солнца не мешает. Река несёт воду к морю, ветер гонит облака, и дождь возвращает воду земле. Так устроен круг воды, который в книгах называют water cycle. Птицы летят на юг осенью и возвращаются весной, когда тает лёд и день становится длиннее."
TM="python3 $ROOT/tests/tiny_model.py"
{ $TM "$W/m.asmbin" --dim 512 --head-dim 256 && $TM "$W/m2.asmbin" --dim 512 --head-dim 256 --layers 2 &&
  $TM "$W/e.asmbin" --dim 512 --head-dim 256 --layers 2 --end-gain 0 &&
  $TM "$W/n.asmbin" --dim 512 --head-dim 256 --tokenizer-flags 1 --layers 2 &&
  $TM "$W/h.asmbin" --dim 512 --head-dim 256 --layers 2 --hot 0 --end-gain 0 &&
  $TM "$W/m.asmbin" --question 110 > "$W/ids" && $TM "$W/m2.asmbin" --question 110 > "$W/ids2" &&
  $TM "$W/o.asmbin" --dim 512 --head-dim 256 --layers 2 --seed 2 &&
  $TM "$W/k.asmbin" --dim 512 --head-dim 256 --layers 2 --hot 0 &&
  $TM "$W/m2.asmbin" --encode "$CYR" > "$W/ids_cyr" &&
  $TM "$W/p.asmbin" --dim 2048 --head-dim 256 --low-rank 64 --layers 2 --ple; } > "$W/log/models" 2>&1 ||
    { cat "$W/log/models"; echo "FAIL  models"; exit 1; }
# the same seed, the same bytes
$TM "$W/again.asmbin" --dim 512 --head-dim 256 > /dev/null && cmp -s "$W/m.asmbin" "$W/again.asmbin" && cmp -s "$W/m.asmbin.mtp" "$W/again.asmbin.mtp" ||
    { echo "FAIL  models: two runs of tiny_model.py with one seed differ"; exit 1; }
rm -f "$W"/again.asmbin*
# the files of --head-pq (aarch64/heads.s) for two of them, by scripts/export_head_fast.py: only with one do several
# answers at once have drafts (joint.s); h.asmbin's answers are any tokens, not a few frequent ones
T2=2
[ "$CORES" -ge 2 ] || T2=1
{ python3 "$ROOT/tests/tiny_head.py" "$E" "$W/m2.asmbin" "$W/m2.apq3" -t $T2 -c 1024 &&
  python3 "$ROOT/tests/tiny_head.py" "$E" "$W/h.asmbin" "$W/h.apq3" -t $T2 -c 1024 &&
  python3 "$ROOT/tests/tiny_head.py" "$E" "$W/k.asmbin" "$W/k.apq3" -t $T2 -c 1024; } > "$W/log/heads" 2>&1 ||
    { cat "$W/log/heads"; echo "FAIL  models: tests/tiny_head.py"; exit 1; }

# -t: the engine's threads. Beside each other the tests have a core each: one thread, and aarch64/threads.s has
# nothing to do then. ref_check, mtp_ref_check, script_check and head_check therefore run with two, whatever the machine has
TH=1
[ "$JOBS" -ge "$CORES" ] || TH=$((CORES / JOBS))
[ $TH -le 4 ] || TH=4
M4="-m $W/m.asmbin -t $TH --kv f16 --mtp $W/m.asmbin.mtp --mtp-spec"       # four layers
M2="-m $W/m2.asmbin -t $TH --kv f16 --mtp $W/m2.asmbin.mtp --mtp-spec"     # two: one of each kind
SERVE="python3 $ROOT/scripts/serve.py --engine $E"
S4="$SERVE --model $W/m.asmbin --mtp $W/m.asmbin.mtp"
S2="$SERVE --model $W/m2.asmbin --mtp $W/m2.asmbin.mtp"
PY="python3 $ROOT/tests"

# sample_check in the quick list: on h.asmbin: m2.asmbin's largest logit is so far above the rest that every draw of every kind is that token
# (measured: "1 different ones", answers of 0 tokens), and a top-k that leaves one token too many passes there
# sample_check in the full list: m.asmbin has the weakness of m2.asmbin: 2 different tokens in 28 draws, a second one only at temperature 2.5
# and 3 (measured). This line stays for the drafts of four layers; the rules are tested by sample_check_head, on h.asmbin
# (no comment lines inside the two lists: each line there is a test)
# name | environment | command        (the longest first: the workers take them in turn)
if [ $QUICK = 1 ]; then
cat > "$W/list" <<EOF
tokenizer_check||$PY/tokenizer_check.py model $E $W/m.asmbin --every 16 --jobs 1
tokenizer_nfc||$PY/tokenizer_check.py model $E $W/n.asmbin --every 16 --jobs 1
mtp_budget||$PY/mtp_budget.py $E -m $W/e.asmbin -t $TH --kv f16 --mtp $W/e.asmbin.mtp
sample_check||$PY/sample_check.py --quick --drafts "--mtp $W/h.asmbin.mtp --mtp-spec --mtp-draft 3" --drafts "--head-pq $W/h.apq3" --drafts "--head-pq $W/h.apq3 --mtp $W/h.asmbin.mtp --mtp-spec --mtp-draft 3" $E $W/h.asmbin -t $TH -c 1024 --kv f16
serve_joint|IDS=$W/ids2 RUNS=8 TOKENS=12|$PY/serve_joint.py $E $M2 -c 1024 --talks 4
joint_whole_keep|WORDS=$W/ids_cyr|$PY/joint_whole.py $E -m $W/k.asmbin --mtp $W/k.asmbin.mtp --mtp-spec --mtp-draft 3 --head-pq $W/k.apq3 -t $TH -c 1024 --talks 4 --keep-script 1000
serve_joint_keep|IDS=$W/ids_cyr RUNS=8 TOKENS=12|$PY/serve_joint.py $E -m $W/h.asmbin -t $TH --kv f16 --mtp $W/h.asmbin.mtp --mtp-spec --head-pq $W/h.apq3 -c 1024 --talks 4 --keep-script 1000
serve_joint_fixed|IDS=$W/ids_cyr RUNS=8 TOKENS=12 DRAW=2|$PY/serve_joint.py $E -m $W/h.asmbin -t $TH --kv f16 --mtp $W/h.asmbin.mtp --mtp-spec --head-pq $W/h.apq3 -c 1024 --talks 4 --keep-script 1000
serve_talks_one|IDS=$W/ids2 RUNS=14|$PY/serve_talks.py $EZ $M2 -c 263 -- $EZ $M2 -c 263 --talks 1
talks_sys||$PY/talks_sys.py $EZ $M2 -c 1024
talks_cut||$PY/talks_cut.py $EZ -m $W/m2.asmbin -t $TH -c 512
soc_rest||$PY/soc_rest.py $E -m $W/e.asmbin -t $TH --kv f16 --mtp $W/e.asmbin.mtp --mtp-spec -c 1024 --talks 4
joint_busy||$PY/joint_busy.py $EZ -m $W/h.asmbin -t $TH --kv f16 --mtp $W/h.asmbin.mtp --mtp-spec -c 1024 --talks 4
joint_seen||$PY/joint_seen.py $E $M4 -c 1024 --talks 4
ref_check||$PY/ref_check.py $E $W/m2.asmbin -t 1 -c 1024 && $PY/ref_check.py $E $W/m2.asmbin -t 2 -c 1024 --kv f16
mtp_ref_check|SEEDS=8|$PY/mtp_ref_check.py $E $W/e.asmbin -t $T2 -c 1024
script_check|HEAD=$W/h.apq3|$PY/script_check.py $E $W/h.asmbin -t $T2 -c 1024
serve_snap||$PY/serve_snap.py $EZ -m $W/m2.asmbin -t $TH -c 1024 --kv f16
head_check||$PY/head_check.py $E $W/h.asmbin $W/h.apq3 -t 2 -c 1024
joint_whole||$PY/joint_whole.py $E -m $W/m2.asmbin --mtp $W/m2.asmbin.mtp --mtp-spec --mtp-draft 3 --head-pq $W/m2.apq3 -t $TH -c 1024 --talks 4
ple||sh $ROOT/tests/run_all.sh --ple $E $W/p.asmbin $TH
serve_typing|N=4|$PY/serve_typing.py $S2 --ctx 1024 --talks 3 --port $((PORT + 3)) -- -t $TH --kv f16
serve_parts|IDS=$W/ids2|$PY/serve_parts.py $EZ $M2 -c 1024 -- $EZ $M2 -c 1024 --talks 2
serve_files|IDS=$W/ids DOC=70 KEEP=$W/files|$PY/serve_files.py $EZ $M4 -c 1024
files_bad|IDS=$W/ids2 OTHER_MODEL=$W/o.asmbin KEEP=$W/files_bad|$PY/files_bad.py $EZ -m $W/m2.asmbin -t $TH --kv f16 --mtp $W/m2.asmbin.mtp --mtp-spec -c 256
serve_talks|IDS=$W/ids2 RUNS=14|$PY/serve_talks.py $EZ $M2 -c 1024 -- $EZ $M2 -c 1024 --talks 3
serve_cut_stop|IDS=$W/ids2 RUN=256 RUNS=4 ONLY=stop|$PY/serve_cut.py $W/engine_short $M2 -c 2048
serve_cut_parts|IDS=$W/ids2 RUN=256 RUNS=4 ONLY="parts kept short shared"|$PY/serve_cut.py $W/engine_short $M2 -c 2048
serve_together|ASKS=6 TOKENS=12 ROUNDS=1 PORT=$((PORT + 1))|$PY/serve_together.py $S2 --ctx 1024 --talks 5 --together 3 -- -t $TH --kv f16
serve_words|VISITORS=3 ASKS=2 TOKENS=6 LONG=16 PAUSE=0.2 PORT=$((PORT + 2))|$PY/serve_words.py $S2 --ctx 1024 --talks 5 --together 3 -- -t $TH --kv f16
mtntest|QEMU=${RUN:-env}|sh $ROOT/aarch64/mtntest.sh $TH
serve_stops||$PY/serve_stops.py
serve_tools||$PY/serve_tools.py
serve_part||$PY/serve_part.py
serve_docs||$PY/serve_docs.py
serve_check||$PY/serve_check.py
serve_rests||$PY/serve_rests.py
EOF
else
cat > "$W/list" <<EOF
serve_soak|ROUNDS=12 WARM=3|$PY/serve_soak.py $S4 --ctx 2048 --talks 6 --together 4 --port $((PORT + 4)) --docs $W/docs -- -t $TH --kv f16
serve_talks|IDS=$W/ids RUNS=40|$PY/serve_talks.py $EZ $M4 -c 1024 -- $EZ $M4 -c 1024 --talks 3
joint_whole_keep|WORDS=$W/ids_cyr|$PY/joint_whole.py $E -m $W/k.asmbin --mtp $W/k.asmbin.mtp --mtp-spec --mtp-draft 3 --head-pq $W/k.apq3 -t $TH -c 1024 --talks 4 --keep-script 1000
serve_joint_keep|IDS=$W/ids_cyr|$PY/serve_joint.py $E -m $W/h.asmbin -t $TH --kv f16 --mtp $W/h.asmbin.mtp --mtp-spec --head-pq $W/h.apq3 -c 1024 --talks 4 --keep-script 1000
serve_joint_fixed|IDS=$W/ids_cyr DRAW=2|$PY/serve_joint.py $E -m $W/h.asmbin -t $TH --kv f16 --mtp $W/h.asmbin.mtp --mtp-spec --head-pq $W/h.apq3 -c 1024 --talks 4 --keep-script 1000
serve_talks_one|IDS=$W/ids2 RUNS=40|$PY/serve_talks.py $EZ $M2 -c 263 -- $EZ $M2 -c 263 --talks 1
talks_sys||$PY/talks_sys.py $EZ $M2 -c 1024
talks_cut||$PY/talks_cut.py $EZ -m $W/m2.asmbin -t $TH -c 512
soc_rest||$PY/soc_rest.py $E -m $W/e.asmbin -t $TH --kv f16 --mtp $W/e.asmbin.mtp --mtp-spec -c 1024 --talks 4
joint_busy||$PY/joint_busy.py $EZ -m $W/h.asmbin -t $TH --kv f16 --mtp $W/h.asmbin.mtp --mtp-spec -c 1024 --talks 4
joint_seen||$PY/joint_seen.py $E $M4 -c 1024 --talks 4
serve_cut|IDS=$W/ids|$PY/serve_cut.py $E $M4 -c 10400
serve_words|PORT=$((PORT + 2))|$PY/serve_words.py $S4 --ctx 2048 --talks 6 --together 4 -- -t $TH --kv f16
serve_files|IDS=$W/ids DOC=70 KEEP=$W/files|$PY/serve_files.py $EZ $M4 -c 1024
files_bad|IDS=$W/ids2 OTHER_MODEL=$W/o.asmbin KEEP=$W/files_bad|$PY/files_bad.py $EZ -m $W/m2.asmbin -t $TH --kv f16 --mtp $W/m2.asmbin.mtp --mtp-spec -c 256
serve_files_talks|IDS=$W/ids DOC=70 KEEP=$W/files3|$PY/serve_files.py $EZ $M4 -c 1024 --talks 3
serve_together|PORT=$((PORT + 1))|$PY/serve_together.py $S4 --ctx 2048 --talks 6 --together 4 -- -t $TH --kv f16
serve_typing||$PY/serve_typing.py $S4 --ctx 2048 --talks 3 --port $((PORT + 3)) -- -t $TH --kv f16
serve_joint|IDS=$W/ids DRAW=1|$PY/serve_joint.py $E $M4 -c 1024 --talks 4
serve_parts|IDS=$W/ids|$PY/serve_parts.py $EZ $M4 -c 1024 -- $EZ $M4 -c 1024 --talks 2
sample_check||$PY/sample_check.py --drafts "--mtp $W/m.asmbin.mtp --mtp-spec --mtp-draft 3" $E $W/m.asmbin -t $TH -c 1024 --kv f16
sample_check_head||$PY/sample_check.py --drafts "--mtp $W/h.asmbin.mtp --mtp-spec --mtp-draft 3" --drafts "--head-pq $W/h.apq3" --drafts "--head-pq $W/h.apq3 --mtp $W/h.asmbin.mtp --mtp-spec --mtp-draft 3" $E $W/h.asmbin -t $TH -c 1024 --kv f16
mtp_budget||$PY/mtp_budget.py $E -m $W/e.asmbin -t $TH --kv f16 --mtp $W/e.asmbin.mtp
tokenizer_check||$PY/tokenizer_check.py model $E $W/m.asmbin --jobs 1
tokenizer_nfc||$PY/tokenizer_check.py model $E $W/n.asmbin --jobs 1
ref_check||$PY/ref_check.py $E $W/m2.asmbin -t 1 -c 1024 && $PY/ref_check.py $E $W/m2.asmbin -t 2 -c 1024 --kv f16
mtp_ref_check||$PY/mtp_ref_check.py $E $W/e.asmbin -t $T2 -c 1024
script_check|HEAD=$W/h.apq3 FULL=1|$PY/script_check.py $E $W/h.asmbin -t $T2 -c 1024
serve_snap||$PY/serve_snap.py $EZ -m $W/m2.asmbin -t $TH -c 1024 --kv f16
head_check||$PY/head_check.py $E $W/h.asmbin $W/h.apq3 -t 2 -c 1024
joint_whole||$PY/joint_whole.py $E -m $W/m2.asmbin --mtp $W/m2.asmbin.mtp --mtp-spec --mtp-draft 3 --head-pq $W/m2.apq3 -t $TH -c 1024 --talks 4
ple||sh $ROOT/tests/run_all.sh --ple $E $W/p.asmbin $TH
serve_check||$PY/serve_check.py
serve_rests||$PY/serve_rests.py
serve_docs||$PY/serve_docs.py
serve_stops||$PY/serve_stops.py
serve_tools||$PY/serve_tools.py
serve_part||$PY/serve_part.py
mtntest|QEMU=${RUN:-env}|sh $ROOT/aarch64/mtntest.sh $TH
EOF
fi
mkdir -p "$W/files" "$W/files3" "$W/docs"

# worker k of JOBS: the tests k, k + JOBS, .. of the list, one after the other
worker() {
    n=0
    while IFS='|' read -r name vars cmd; do
        n=$((n + 1))
        [ $(((n - 1) % JOBS)) = "$1" ] || continue
        if [ -n "$ONLY" ]; then case " $ONLY " in *" $name "*) ;; *) continue ;; esac; fi
        if [ $FIRST = 1 ] && [ -s "$W/failures" ]; then echo "skip  $name  (--fail-fast)"; continue; fi
        s=$(date +%s)
        # (a directory of its own for what a test leaves in the temporary one; no input: an engine must not wait for ours)
        mkdir -p "$W/tmp.$name"
        if (cd "$ROOT" && eval "env TMPDIR=$W/tmp.$name $vars $cmd") > "$W/log/$name" 2>&1 < /dev/null; then
            echo "ok    $name  $(($(date +%s) - s)) s"
        else
            cp "$W/log/$name" "$KEEP/$name.log"
            echo "FAIL  $name  $(($(date +%s) - s)) s  (output: $KEEP/$name.log)"
            echo "$name" >> "$W/failures"
        fi
    done < "$W/list"
}

echo "tests: $JOBS at a time, the engine's threads: $TH$([ $QUICK = 1 ] && echo ', --quick')$([ -n "$RUN" ] && echo ", under $RUN")"
k=0
while [ $k -lt "$JOBS" ]; do
    worker $k &
    k=$((k + 1))
done
wait
if [ -s "$W/failures" ]; then
    echo "FAILED: $(tr '\n' ' ' < "$W/failures") in $(($(date +%s) - T0)) s; their output is in $KEEP"
    find "$W" -mindepth 1 -maxdepth 1 ! -name failed -exec rm -rf {} +
    exit 1
fi
echo "all tests passed in $(($(date +%s) - T0)) s"
rm -rf "$W"
exit 0
