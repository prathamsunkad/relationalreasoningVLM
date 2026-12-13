"""Export every result available now into small CSVs for the shareable page."""
import csv, json, math, os, sys
import numpy as np
I = os.path.expanduser('~/scratch/iraven-arch-eval'); V = os.path.expanduser('~/scratch/vlm-bench'); OUT = sys.argv[1]
os.makedirs(OUT, exist_ok=True)
def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h
def mcn(x, y):
    b = int(sum(i and not j for i, j in zip(x, y))); c = int(sum(j and not i for i, j in zip(x, y))); n = b + c
    return b, c, (1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n))
def write(name, rows):
    with open(os.path.join(OUT, name), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
LAB = dict(lora='LoRA ep6', hybrid='Hybrid', hybrid_zero='Hybrid, SA input off', sa='Slot Abstractor')
def vec(m, pack):
    names = [str(n) for n in np.load(f'{I}/packs/{pack}.npz')['name']]
    if m == 'lora':
        d = {r['file']: bool(r['correct']) for r in json.load(open(f'{I}/results/full/lora/{pack}.json'))}
    elif m == 'sa':
        d = {r['file']: bool(r['correct']['20261123']) for r in json.load(open(f'{I}/results/full/sa/{pack}.json'))['predictions']}
    else:
        d = {names[r['index']]: bool(r['correct']) for r in json.load(open(f'{I}/results/full/{m}/{pack}.json'))['predictions']}
    assert set(d) == set(names), (m, pack)
    return [d[n] for n in names]
CFG = ['center_single', 'distribute_four', 'distribute_nine', 'left_center_single_right_center_single',
       'up_center_single_down_center_single', 'in_center_single_out_center_single', 'in_distribute_four_out_center_single']
SHORT = dict(center_single='Center', distribute_four='2x2 grid', distribute_nine='3x3 grid',
             left_center_single_right_center_single='Left-right', up_center_single_down_center_single='Up-down',
             in_center_single_out_center_single='Out-in center', in_distribute_four_out_center_single='Out-in grid')
MODELS = ['lora', 'hybrid', 'hybrid_zero', 'sa']
allv = {m: [] for m in MODELS}; rows = []
for c in CFG:
    r = dict(configuration=c, label=SHORT[c], n=2000)
    for m in MODELS:
        v = vec(m, f'iraven_{c}'); allv[m] += v; r[m] = round(sum(v) / len(v), 5)
    rows.append(r)
write('iraven_by_configuration.csv', rows)
write('iraven_overall.csv', [dict(model_key=m, model=LAB[m], accuracy=round(sum(allv[m]) / len(allv[m]), 5),
      ci_low=round(wilson(sum(allv[m]), len(allv[m]))[0], 5), ci_high=round(wilson(sum(allv[m]), len(allv[m]))[1], 5),
      correct=sum(allv[m]), n=len(allv[m])) for m in MODELS])
tests = []
for x, y in [('hybrid', 'lora'), ('hybrid', 'hybrid_zero'), ('hybrid', 'sa'), ('sa', 'lora')]:
    b, c, p = mcn(allv[x], allv[y])
    tests.append(dict(test=f'iraven:{x}-{y}', scope='I-RAVEN (14,000)', comparison=f'{LAB[x]} vs {LAB[y]}',
                      diff_points=round(100 * (sum(allv[x]) - sum(allv[y])) / len(allv[x]), 2), b=b, c=c, p=float(f'{p:.3g}')))
seeds = {s: [] for s in ['20261123', '0', '1']}
for c in CFG:
    for r in json.load(open(f'{I}/results/full/sa/iraven_{c}.json'))['predictions']:
        for s in seeds: seeds[s].append(bool(r['correct'][s]))
write('sa_seeds.csv', [dict(seed=s, accuracy=round(sum(v) / len(v), 5), n=len(v)) for s, v in seeds.items()])
PUB = dict(lora=0.603, sa=0.610, hybrid=0.662, hybrid_zero=0.598)
parts = [f'pgm5000_{i}' for i in range(5) if all(os.path.exists(f'{I}/results/full/{m}/pgm5000_{i}.json') for m in MODELS)]
pv = {m: sum((vec(m, p) for p in parts), []) for m in MODELS}
write('pgm_check.csv', [dict(model_key=m, model=LAB[m], accuracy=round(sum(pv[m]) / len(pv[m]), 5),
      ci_low=round(wilson(sum(pv[m]), len(pv[m]))[0], 5), ci_high=round(wilson(sum(pv[m]), len(pv[m]))[1], 5),
      n=len(pv[m]), published_5000=PUB[m]) for m in MODELS])
for x, y in [('hybrid', 'lora'), ('hybrid', 'hybrid_zero'), ('hybrid', 'sa'), ('sa', 'lora')]:
    b, c, p = mcn(pv[x], pv[y])
    tests.append(dict(test=f'pgm:{x}-{y}', scope=f'PGM ({len(pv[x]):,})', comparison=f'{LAB[x]} vs {LAB[y]}',
                      diff_points=round(100 * (sum(pv[x]) - sum(pv[y])) / len(pv[x]), 2), b=b, c=c, p=float(f'{p:.3g}')))
BL = dict(base='Base InternVL3.5-1B', lora='LoRA ep6', hybrid='Hybrid LoRA')
TN = dict(pope_adversarial='POPE adversarial', pope_popular='POPE popular', pope_random='POPE random',
          mmbench11='MMBench v1.1 (CircularEval)', mmstar='MMStar', ai2d='AI2D')
PUBB = dict(mmbench11=0.699, mmstar=0.519, ai2d=0.711)
bench = []
for t in TN:
    if not all(os.path.exists(f'{V}/results/full/{t}/{m}.json') for m in BL): continue
    units = {}
    for m in BL:
        d = json.load(open(f'{V}/results/full/{t}/{m}.json')); s = d['summary']; recs = d['records']
        if 'group' in recs[0]:
            g = {}
            for r in recs: g.setdefault(r['group'], []).append(r['correct'])
            keys = sorted(g, key=int); u = [all(g[k]) for k in keys]
        else:
            u = [r['correct'] for r in recs]
        units[m] = u; lo, hi = wilson(sum(u), len(u))
        bench.append(dict(task_key=t, task=TN[t], model_key=m, model=BL[m], accuracy=round(sum(u) / len(u), 5),
                          ci_low=round(lo, 5), ci_high=round(hi, 5), n=len(u),
                          f1=round(s['f1'], 5) if 'f1' in s else '', yes_ratio=round(s['yes_ratio'], 5) if 'yes_ratio' in s else '',
                          single_pass=round(s['accuracy_single'], 5) if 'accuracy_single' in s else '',
                          valid_answer_rate=round(s['in_format'], 5), published_base=PUBB.get(t, '')))
    for x, y in [('lora', 'base'), ('hybrid', 'base'), ('hybrid', 'lora')]:
        b, c, p = mcn(units[x], units[y])
        tests.append(dict(test=f'{t}:{x}-{y}', scope=TN[t], comparison=f'{BL[x]} vs {BL[y]}',
                          diff_points=round(100 * (sum(units[x]) - sum(units[y])) / len(units[x]), 2), b=b, c=c, p=float(f'{p:.3g}')))
write('benchmarks.csv', bench)
pope = [r for r in bench if r['task_key'].startswith('pope_')]
write('pope_average.csv', [dict(model_key=m, model=BL[m], f1_avg=round(sum(r['f1'] for r in pope if r['model_key'] == m) / 3, 5),
      published_base=(0.868 if m == 'base' else '')) for m in BL])
write('tests.csv', tests)
print('parts', parts)
