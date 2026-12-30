#!/usr/bin/env python3
"""tiny_head.py ENGINE MODEL OUT.apq3 [engine options]: the file of asm-llm --head-pq (aarch64/heads.s) for a small model
of tests/tiny_model.py, made as for the real one, by scripts/export_head_fast.py:

  1. the LM head's rows of MODEL (an .asmbin v7 with its head in Q6_K rows) as a GGUF with the one tensor output.weight
     (f32), next to OUT;
  2. the head's inputs of RUNS (8) prompts of PROMPT (100) random tokens and their answers of up to 60, recorded by
     ENGINE -m MODEL --mtp MODEL.mtp --mtp-spec --mtp-draft 3 --head-log ..;
  3. scripts/export_head_fast.py GGUF OUT LOGS --frequent 256 --short 16 --short-drafts 8.

With it the engine takes the tokens from the rows' codes (heads.s), and several answers at once have drafts (joint.s:
only then). A few hundred inputs are few for the thresholds: the token may be another than the whole head's more often
than with the real file; a test has to compare runs that both have the file.

export_head_fast.py's workers are given a function of export_head_pq.py, which it loads by its path: Python does not find
it under that name again ("Can't pickle <function kmeans>: it's not the same object as export_head_pq.kmeans") unless
--codes is given. Here the script is loaded with both modules under their names, which is all it takes.
Needs numpy."""
import importlib.util, os, random, struct, subprocess, sys, tempfile

import numpy as np

SCRIPTS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts")


def load(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(SCRIPTS, name + ".py"))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def main():
    engine, model, out, options = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4:]
    runs, prompt = int(os.environ.get("RUNS") or 8), int(os.environ.get("PROMPT") or 100)
    with open(model, "rb") as f:
        head = f.read(512)
    vocab, t_size = struct.unpack_from("<I", head, 32)[0], struct.unpack_from("<Q", head, 472)[0]
    chat = struct.unpack_from("<8I", head, 192)
    ref, xq = load("ref_q4"), load("export_gguf_q4")
    with tempfile.TemporaryDirectory() as tmp:
        table = os.path.join(tmp, "table")
        with open(table, "wb") as f:
            f.truncate(t_size)
        m = ref.Model(model, table)
        if not m.flags7 & 8: sys.exit("the model's head is not in Q6_K rows")
        rb = m.dim // 256 * 210
        w = xq.q6k_asm_dequant(np.frombuffer(m.mm, np.uint8, m.vocab * rb, m.off_lm), m.vocab, m.dim).astype("<f4")
        name = b"output.weight"
        g = struct.pack("<4sIQQ", b"GGUF", 3, 1, 0) + struct.pack("<Q", len(name)) + name + struct.pack("<I2QIQ", 2, m.dim, m.vocab, 0, 0)
        gguf = out + ".gguf"
        with open(gguf, "wb") as f:
            f.write(g + bytes(-len(g) % 32) + w.tobytes())
        rnd, logs = random.Random(int(os.environ.get("SEED") or 1)), []
        words = [i for i in range(256, vocab - 64) if i not in chat]
        for r in range(runs):
            logs.append(os.path.join(tmp, f"head{r}.log"))
            ids = ",".join(str(rnd.choice(words)) for _ in range(prompt))
            p = subprocess.run([engine, "-m", model, "--mtp", model + ".mtp", "--mtp-spec", "--mtp-draft", "3", "--head-log", logs[-1],
                                "--raw", "--tokens", ids, "-n", "60"] + options, capture_output=True)
            if p.returncode or not os.path.getsize(logs[-1]): sys.exit(f"the engine's exit code {p.returncode}:\n{p.stderr.decode()[-400:]}")
        fast = load("export_head_fast")
        sys.modules["export_head_pq"] = fast.pq
        sys.argv = ["export_head_fast.py", gguf, out] + logs + ["--frequent", "256", "--short", "16", "--short-drafts", "8",
                                                                "--jobs", str(min(2, os.cpu_count() or 1))]
        fast.main()


if __name__ == "__main__":
    main()
