"""Accuracy and paired McNemar tests for the InternVL LoRA-first hybrids (H15 at 20% data, H16 at 5% data).

Reads the per-puzzle score files written by tools/eval_interleave_checkpoint.py (gzipped JSON:
{"summary": {...}, "predictions": [{"id", "target", "prediction", "correct", ...}]}) and writes a Markdown report.

    python tools/report_internvl_hybrid.py h15 results/internvl_h15 > results/internvl_h15/report.md
    python tools/report_internvl_hybrid.py h16 results/internvl_h16 > results/internvl_h16/report.md

H15's control selected update 0 (validation loss never improved), so its weights equal the starting epoch-6 LoRA;
its test score is the "VLM alone" column of results/internvl_sa/complement_test5000_e6/records.jsonl.gz.
"""
import gzip
import json
import math
import os
import sys


def load_scores(path):
    with gzip.open(path, "rt") as f:
        d = json.load(f)
    return {p["id"]: bool(p["correct"]) for p in d["predictions"]}, d["summary"]


def load_vlm_alone(path):
    """VLM-alone correctness from a complement records file (keyed like the score files: pgm/neutral/test/<n>)."""
    out = {}
    with gzip.open(path, "rt") as f:
        for line in f:
            r = json.loads(line)
            n = r["file"].rsplit("_", 1)[1].split(".")[0]
            v = r["vlm"]
            out[f"pgm/neutral/test/{n}"] = max(range(len(v)), key=v.__getitem__) == r["target"]
    return out


def acc(c):
    return 100.0 * sum(c.values()) / len(c)


def wilson(c, z=1.96):
    n, k = len(c), sum(c.values())
    p = k / n
    d = 1 + z * z / n
    m = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return 100 * (m - h), 100 * (m + h)


def mcnemar(a, b):
    """Exact two-sided McNemar test on the puzzles both models scored."""
    ids = a.keys() & b.keys()
    x = sum(a[i] and not b[i] for i in ids)
    y = sum(b[i] and not a[i] for i in ids)
    n, k = x + y, min(x, y)
    p = min(1.0, 2 * sum(math.comb(n, j) for j in range(k + 1)) / 2 ** n) if n else 1.0
    return x, y, p, len(ids)


def fmt_p(p):
    return f"{p:.2g}" if p >= 1e-3 else f"{p:.1e}"


def table(models, pairs, title):
    lines = [f"### {title}", "", "| Model | Accuracy | 95% CI | n |", "|---|---|---|---|"]
    for name, c in models.items():
        lo, hi = wilson(c)
        lines.append(f"| {name} | {acc(c):.2f}% | {lo:.1f}-{hi:.1f}% | {len(c)} |")
    lines += ["", "| Comparison | Difference | Only A right | Only B right | McNemar p |", "|---|---|---|---|---|"]
    for a, b in pairs:
        x, y, p, n = mcnemar(models[a], models[b])
        lines.append(f"| {a} vs {b} | {acc(models[a]) - acc(models[b]):+.2f} | {x} | {y} | {fmt_p(p)} |")
    return "\n".join(lines) + "\n"


def main():
    which, root = sys.argv[1], sys.argv[2]
    sc = os.path.join(root, "scores")
    out = []
    if which == "h15":
        repo = os.path.dirname(os.path.dirname(os.path.abspath(root)))
        vlm = load_vlm_alone(os.path.join(repo, "results/internvl_sa/complement_test5000_e6/records.jsonl.gz"))
        m = {"Hybrid": load_scores(f"{sc}/test_none.json.gz")[0],
             "Control (= starting epoch-6 LoRA)": vlm,
             "Hybrid, token zeroed": load_scores(f"{sc}/test_zero.json.gz")[0],
             "Hybrid, shuffled across candidates": load_scores(f"{sc}/test_shuffle_cand.json.gz")[0],
             "Hybrid, shuffled across puzzles": load_scores(f"{sc}/test_shuffle_puzzle.json.gz")[0]}
        out.append("# InternVL H15: LoRA-first hybrid on the epoch-6 LoRA, 20% data (test, 5,000 puzzles)\n")
        out.append("LoRA and Slot Abstractor both trained on the same 240k puzzles. Hybrid = Yiran's run, selected at "
                   "update 3,500. Control = the same recipe with the relation token always zero; it selected update 0 "
                   "(validation loss never improved), so its weights are the starting LoRA and its score is the VLM-alone "
                   "column of `results/internvl_sa/complement_test5000_e6`. Slot Abstractor alone: 61.0%; cross-fitted "
                   "score ensemble of LoRA and Slot Abstractor: 67.0% (same folder).\n")
        out.append(table(m, [("Hybrid", "Control (= starting epoch-6 LoRA)"),
                             ("Hybrid, token zeroed", "Control (= starting epoch-6 LoRA)"),
                             ("Hybrid", "Hybrid, token zeroed"),
                             ("Hybrid, token zeroed", "Hybrid, shuffled across candidates"),
                             ("Hybrid, token zeroed", "Hybrid, shuffled across puzzles")], "Test"))
        vm = {k: load_scores(f"{sc}/val_{k}.json.gz")[0] for k in ("none", "zero", "shuffle_cand", "shuffle_puzzle")}
        out.append(table({"Hybrid": vm["none"], "Hybrid, token zeroed": vm["zero"],
                          "Hybrid, shuffled across candidates": vm["shuffle_cand"],
                          "Hybrid, shuffled across puzzles": vm["shuffle_puzzle"]},
                         [("Hybrid", "Hybrid, token zeroed")], "Validation (1,000 puzzles; the hybrid was selected on these)"))
    elif which == "h16":
        out.append("# InternVL H16: LoRA-first hybrid at 5% data (test, 5,000 puzzles)\n")
        out.append("LoRA and Slot Abstractor both trained on the same 60k puzzles. Branch: the 5% Slot Abstractor at "
                   "epoch index 24 (30.6% val alone; `teacher/`). Each pair starts from the 5% LoRA after epoch 1 or 2 "
                   "and trains one pass over the 60k (3,750 updates); the control is the same recipe with the relation "
                   "token always zero. All scored on NVIDIA L40S.\n")
        for e in ("e1", "e2"):
            m = {"Starting LoRA": load_scores(f"{sc}/test_{e}_start.json.gz")[0],
                 "Control": load_scores(f"{sc}/test_{e}_control.json.gz")[0],
                 "Hybrid": load_scores(f"{sc}/test_{e}_hybrid.json.gz")[0],
                 "Hybrid, token zeroed": load_scores(f"{sc}/test_{e}_hybrid_off.json.gz")[0]}
            out.append(table(m, [("Hybrid", "Control"), ("Hybrid, token zeroed", "Control"),
                                 ("Control", "Starting LoRA"), ("Hybrid", "Starting LoRA")],
                             f"Epoch-{e[1]} LoRA"))
    else:
        raise SystemExit("usage: report_internvl_hybrid.py h15|h16 <results dir>")
    print("\n".join(out))


if __name__ == "__main__":
    main()
