"""Summarise the zero-shot VLM benchmarks: accuracy (Wilson 95%), POPE F1 and yes-ratio, answer-format rate, and paired
exact McNemar tests (same questions) between models.   python bench_analyze.py --work DIR [--tag full]
Writes results/<tag>/report.md and summary.json."""
import argparse
import json
import math
import os

ap = argparse.ArgumentParser()
ap.add_argument('--work', required=True)
ap.add_argument('--tag', default='full')
a = ap.parse_args()
R = os.path.join(a.work, 'results', a.tag)
TASKS = ['pope_adversarial', 'pope_popular', 'pope_random', 'mmbench11', 'mmstar', 'ai2d']
MODELS = ['base', 'lora', 'hybrid']
LABEL = dict(base='InternVL3.5-1B (base)', lora='+ PGM LoRA ep6', hybrid='+ hybrid H15 LoRA')
NAME = dict(pope_adversarial='POPE adversarial', pope_popular='POPE popular', pope_random='POPE random',
            mmbench11='MMBench v1.1 EN dev (CircularEval)', mmstar='MMStar', ai2d='AI2D test')
PUBLISHED = dict(pope='86.8 (POPE avg)', mmbench11='69.9 (MMB v1.1 EN)', mmstar='51.9', ai2d='71.1 w/ mask, 81.8 w/o')   # InternVL3.5 paper, arXiv 2508.18265 Tables 4 and 6


def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def mcnemar(x, y):
    b = sum(i and not j for i, j in zip(x, y)); c = sum(j and not i for i, j in zip(x, y)); n = b + c
    if n == 0:
        return b, c, 1.0
    return b, c, min(1.0, 2 * sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)


def units(t, m):
    """Per-question correctness in a fixed order: for CircularEval tasks a question is right only if every rotation is."""
    recs = res[(t, m)]['records']
    if 'group' not in recs[0]:
        return [r['id'] for r in recs], [r['correct'] for r in recs]
    g = {}
    for r in recs:
        g.setdefault(r['group'], []).append(r['correct'])
    keys = sorted(g, key=int)
    return keys, [all(g[k]) for k in keys]


res, missing = {}, []
for t in TASKS:
    for m in MODELS:
        f = os.path.join(R, t, m + '.json')
        if os.path.exists(f):
            res[(t, m)] = json.load(open(f))
        else:
            missing.append(f'{t}/{m}')
L, S = [f'# Zero-shot standard VLM benchmarks: base vs PGM LoRA vs hybrid ({a.tag})\n'], dict(missing=missing, tasks={})
if missing:
    L.append(f'**Missing:** {", ".join(missing)}\n')
L.append('Accuracy (95% Wilson interval). Same images, prompts and letter / Yes-No logit readout for every model. '
         'The paper column is VLMEvalKit with generated answers, so it is a reference for the base model, not an exact match.\n')
L.append('| Task | n | ' + ' | '.join(LABEL[m] for m in MODELS) + ' | Published base (paper) |')
L.append('|---|---|' + '---|' * len(MODELS) + '---|')
for t in TASKS:
    have = [m for m in MODELS if (t, m) in res]
    if not have:
        continue
    ids = units(t, have[0])[0]
    for m in have:
        assert units(t, m)[0] == ids, (t, m, 'question set differs')
    row, S['tasks'][t] = [NAME[t], f'{len(ids):,}'], {}
    for m in MODELS:
        if (t, m) not in res:
            row.append('-'); continue
        s = res[(t, m)]['summary']; c = units(t, m)[1]; k = sum(c)
        lo, hi = wilson(k, len(c))
        row.append(f'{100 * k / len(c):.2f}% ({100 * lo:.1f}-{100 * hi:.1f})')
        S['tasks'][t][m] = dict(s, ci95=[lo, hi])
    row.append(PUBLISHED['pope' if t.startswith('pope') else t])
    L.append('| ' + ' | '.join(row) + ' |')
L.append('')
L.append('POPE detail (F1 / yes-ratio; the yes-ratio is 50% in the answer key):\n')
L.append('| Task | ' + ' | '.join(LABEL[m] for m in MODELS) + ' |')
L.append('|---|' + '---|' * len(MODELS))
for t in TASKS[:3]:
    L.append(f'| {NAME[t]} | ' + ' | '.join(
        f'{100 * res[(t, m)]["summary"]["f1"]:.1f} / {100 * res[(t, m)]["summary"]["yes_ratio"]:.1f}%'
        if (t, m) in res else '-' for m in MODELS) + ' |')
L.append('')
if any(('mmbench11', m) in res for m in MODELS):
    L.append('MMBench v1.1 single pass (original option order only) vs CircularEval:\n')
    L.append('| Score | ' + ' | '.join(LABEL[m] for m in MODELS) + ' |')
    L.append('|---|' + '---|' * len(MODELS))
    for key, lab in [('accuracy_single', 'Single pass'), ('accuracy_circular', 'CircularEval')]:
        L.append(f'| {lab} | ' + ' | '.join(f'{100 * res[("mmbench11", m)]["summary"][key]:.2f}%'
                                           if ('mmbench11', m) in res else '-' for m in MODELS) + ' |')
    L.append('')
L.append('Answer format: share of questions where the single most likely next token (whole vocabulary) is a valid option '
         'letter or Yes/No. A drop means the model drifted from answering in the asked format:\n')
L.append('| Task | ' + ' | '.join(LABEL[m] for m in MODELS) + ' |')
L.append('|---|' + '---|' * len(MODELS))
for t in TASKS:
    L.append(f'| {NAME[t]} | ' + ' | '.join(f'{100 * res[(t, m)]["summary"]["in_format"]:.1f}%' if (t, m) in res else '-'
                                           for m in MODELS) + ' |')
L.append('')
L.append('Paired exact McNemar tests on the same questions (b = first right & second wrong, c = the reverse):\n')
L.append('| Task | Comparison | Accuracy difference | b | c | p |')
L.append('|---|---|---|---|---|---|')
S['mcnemar'] = {}
for t in TASKS:
    for x, y in [('lora', 'base'), ('hybrid', 'base'), ('hybrid', 'lora')]:
        if (t, x) in res and (t, y) in res:
            cx = units(t, x)[1]; cy = units(t, y)[1]
            b, c, p = mcnemar(cx, cy); d = 100 * (sum(cx) - sum(cy)) / len(cx)
            L.append(f'| {NAME[t]} | {LABEL[x]} vs {LABEL[y]} | {d:+.2f} points | {b} | {c} | {p:.2g} |')
            S['mcnemar'][f'{t}:{x}_vs_{y}'] = dict(diff_points=d, b=b, c=c, p=p)
L.append('')
L.append('GPUs: ' + ', '.join(sorted({f'{t}={res[(t, m)]["summary"]["gpu"]}' for t, m in res if m == 'base'})) + '\n')
os.makedirs(R, exist_ok=True)
open(os.path.join(R, 'report.md'), 'w').write('\n'.join(L) + '\n')
json.dump(S, open(os.path.join(R, 'summary.json'), 'w'), indent=1)
print('\n'.join(L))
