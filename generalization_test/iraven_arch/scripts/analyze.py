"""Combine the per-pack results into one comparison: accuracy per I-RAVEN configuration, Wilson 95% intervals,
paired exact McNemar tests between models (same puzzles), Slot Abstractor seed spread, predicted-position histograms,
and the PGM 5,000-puzzle pipeline check against the published scores.

  python analyze.py --work DIR [--tag full]      writes results/<tag>/report.md and summary.json
"""
import argparse
import json
import math
import os
from collections import Counter
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument('--work', required=True)
ap.add_argument('--tag', default='full')
a = ap.parse_args()
R = os.path.join(a.work, 'results', a.tag)
CFGS = ['center_single', 'distribute_four', 'distribute_nine', 'left_center_single_right_center_single',
        'up_center_single_down_center_single', 'in_center_single_out_center_single', 'in_distribute_four_out_center_single']
IRAVEN = [f'iraven_{c}' for c in CFGS]
PGM = [f'pgm5000_{i}' for i in range(5)]
MODELS = ['lora', 'sa', 'hybrid', 'hybrid_zero']
LABEL = dict(lora='InternVL3.5-1B + LoRA ep6', sa='Slot Abstractor (20%)', hybrid='Hybrid H15 (LoRA ep6 + SA)',
             hybrid_zero='Hybrid, relation token zeroed')
SA_SEED = '20261123'
PUBLISHED_PGM5000 = dict(lora=60.3, sa=61.0, hybrid=66.2, hybrid_zero=59.8)   # ivl_h15_ep6_hybrid/README.md


def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def mcnemar(x, y):
    """Exact two-sided McNemar on paired 0/1 arrays: b = x right & y wrong, c = x wrong & y right."""
    b = int(np.sum(x & ~y)); c = int(np.sum(~x & y)); n = b + c
    if n == 0:
        return b, c, 1.0
    k = min(b, c)
    p = 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return b, c, min(1.0, p)


def names_of(pack):
    return [str(n) for n in np.load(os.path.join(a.work, 'packs', pack + '.npz'))['name']]


def load(model, pack):
    """-> dict name -> (pred, target, correct[, all-seed corrects]) for one model and pack."""
    f = os.path.join(R, model, pack + '.json')
    if not os.path.exists(f):
        return None
    d = json.load(open(f))
    out = {}
    if model == 'lora':
        for r in d:
            assert 'error' not in r, r
            out[r['file']] = dict(pred=r['pred'], target=r['target'], correct=bool(r['correct']))
    elif model == 'sa':
        for r in d['predictions']:
            out[r['file']] = dict(pred=r['pred'][SA_SEED], target=r['target'], correct=bool(r['correct'][SA_SEED]),
                                  seeds={s: bool(v) for s, v in r['correct'].items()})
    else:
        names = names_of(pack)
        for r in d['predictions']:
            out[names[r['index']]] = dict(pred=r['prediction'], target=r['target'], correct=bool(r['correct']))
    return out


res = {m: {} for m in MODELS}
missing = []
for m in MODELS:
    for p in IRAVEN + PGM:
        x = load(m, p)
        if x is None:
            missing.append(f'{m}/{p}')
        else:
            res[m][p] = x

lines, summ = [], dict(missing=missing, iraven={}, pgm5000={}, mcnemar={}, sa_seeds={})
lines.append(f'# Zero-shot I-RAVEN: LoRA vs Slot Abstractor vs hybrid ({a.tag})\n')
if missing:
    lines.append(f'**Missing results:** {", ".join(missing)}\n')


def block(packs, title):
    """Accuracy per pack and overall for every model that has all packs; returns the overall paired vectors."""
    have = [m for m in MODELS if all(p in res[m] for p in packs)]
    names = {p: names_of(p) for p in packs}
    for m in have:
        for p in packs:
            assert set(res[m][p]) == set(names[p]), (m, p, 'puzzle set differs from the pack')
            for n in names[p]:
                assert res[m][p][n]['target'] == res[have[0]][p][n]['target'], (m, n, 'target mismatch')
    hdr = '| ' + title + ' | n | ' + ' | '.join(LABEL[m] for m in have) + ' |'
    lines.append(hdr)
    lines.append('|' + '---|' * (2 + len(have)))
    vec = {m: [] for m in have}
    table = {}
    for p in packs:
        row = [p.replace('iraven_', '').replace('pgm5000_', 'PGM part '), f'{len(names[p]):,}']
        table[p] = {}
        for m in have:
            c = np.array([res[m][p][n]['correct'] for n in names[p]])
            vec[m].append(c)
            row.append(f'{100 * c.mean():.1f}%')
            table[p][m] = float(c.mean())
        lines.append('| ' + ' | '.join(row) + ' |')
    row = ['**All**', f'{sum(len(names[p]) for p in packs):,}']
    table['all'] = {}
    for m in have:
        c = np.concatenate(vec[m]); vec[m] = c
        lo, hi = wilson(int(c.sum()), len(c))
        row.append(f'**{100 * c.mean():.2f}%** ({100 * lo:.1f}-{100 * hi:.1f})')
        table['all'][m] = dict(acc=float(c.mean()), correct=int(c.sum()), n=len(c), ci95=[lo, hi])
    lines.append('| ' + ' | '.join(row) + ' |')
    lines.append('')
    return vec, table, have


lines.append('## I-RAVEN test (14,000 puzzles, 2,000 per configuration; chance 12.5%)\n')
vec, table, have = block(IRAVEN, 'I-RAVEN configuration')
summ['iraven'] = table
if len(have) >= 2:
    lines.append('Paired exact McNemar tests on the same 14,000 puzzles (b = first right & second wrong, c = the reverse):\n')
    lines.append('| Comparison | Accuracy difference | b | c | p |')
    lines.append('|---|---|---|---|---|')
    for x, y in [('hybrid', 'lora'), ('hybrid', 'sa'), ('sa', 'lora'), ('hybrid', 'hybrid_zero')]:
        if x in vec and y in vec:
            b, c, p = mcnemar(vec[x], vec[y])
            d = 100 * (vec[x].mean() - vec[y].mean())
            lines.append(f'| {LABEL[x]} vs {LABEL[y]} | {d:+.2f} points | {b} | {c} | {p:.2g} |')
            summ['mcnemar'][f'{x}_vs_{y}'] = dict(diff_points=d, b=b, c=c, p=p)
    lines.append('')
if all(p in res['sa'] for p in IRAVEN):
    seeds = sorted(next(iter(res['sa'][IRAVEN[0]].values()))['seeds'])
    accs = {s: float(np.mean([r['seeds'][s] for p in IRAVEN for r in res['sa'][p].values()])) for s in seeds}
    v = np.array(list(accs.values()))
    lines.append(f'Slot Abstractor slot-initialisation seeds on I-RAVEN: '
                 + ', '.join(f'{s}: {100 * x:.2f}%' for s, x in accs.items())
                 + f' (mean {100 * v.mean():.2f}%, sd {100 * v.std(ddof=1):.2f} points). The table uses {SA_SEED}, the seed of the hybrid branch.\n')
    summ['sa_seeds'] = accs
lines.append('Predicted answer position on I-RAVEN (share of puzzles per choice A-H; the answers are near-uniform):\n')
lines.append('| Model | A | B | C | D | E | F | G | H |')
lines.append('|---|---|---|---|---|---|---|---|---|')
tg = Counter(r['target'] for p in IRAVEN for r in res[have[0]][p].values()) if have else Counter()
if have:
    n = sum(tg.values())
    lines.append('| Answer key | ' + ' | '.join(f'{100 * tg[i] / n:.1f}%' for i in range(8)) + ' |')
for m in have:
    cnt = Counter(r['pred'] for p in IRAVEN for r in res[m][p].values()); n = sum(cnt.values())
    lines.append(f'| {LABEL[m]} | ' + ' | '.join(f'{100 * cnt[i] / n:.1f}%' for i in range(8)) + ' |')
lines.append('')

lines.append('## Pipeline check: PGM neutral test, the hybrid\'s 5,000-puzzle subset (in distribution)\n')
_, ptable, phave = block(PGM, 'PGM check')
summ['pgm5000'] = ptable
if phave:
    lines.append('| Model | This run | Published (same 5,000 puzzles) |')
    lines.append('|---|---|---|')
    for m in phave:
        lines.append(f'| {LABEL[m]} | {100 * ptable["all"][m]["acc"]:.2f}% | {PUBLISHED_PGM5000[m]}% |')
    lines.append('')
open(os.path.join(R, 'report.md'), 'w').write('\n'.join(lines) + '\n')
json.dump(summ, open(os.path.join(R, 'summary.json'), 'w'), indent=1)
print('\n'.join(lines))
