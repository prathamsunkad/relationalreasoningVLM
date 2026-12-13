"""Pack the evaluation puzzles into a few compressed files (the scratch file-count quota is nearly full).

I-RAVEN: the 14,000 test puzzles from iraven_eval/data/raw (authors' generator, seed 1234), one pack per configuration.
  Each puzzle keeps its 16 generator panels (8 context, 8 answer choices; 160x160 uint8) and its target, unchanged.
  Puzzles get one global name, IRAVEN_test_<g>.npz with g = 1..14000 (configurations in sorted order, generator
  index ascending), so every model sees the same puzzle under the same name. index.tsv maps names back.
PGM check: the 5,000 PGM neutral test puzzles of the hybrid's plan/test5000.tsv, taken from the verified 200k packs
  of the zero-shot evaluation, in 5 packs of 1,000. Used to confirm each pipeline reproduces its published score.

  python pack_data.py --iraven_raw DIR --pgm_packs DIR --pgm_list test5000.tsv --out DIR
"""
import argparse
import glob
import json
import os
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument('--iraven_raw', required=True)
ap.add_argument('--pgm_packs', required=True)
ap.add_argument('--pgm_list', required=True)
ap.add_argument('--out', required=True)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
manifest = dict(iraven={}, pgm={})

# ---- I-RAVEN
g, index = 0, ['name\tconfiguration\tgenerator_index\ttarget']
for f in sorted(glob.glob(os.path.join(a.iraven_raw, 'iraven_test_*.npz'))):
    cfg = os.path.basename(f)[len('iraven_test_'):-len('.npz')]
    z = np.load(f)
    img, tgt, ks = z['image'], z['target'].astype(np.uint8), z['k']
    assert img.shape[1:] == (16, 160, 160) and img.dtype == np.uint8 and len(img) == len(tgt) == len(ks) == 2000, f
    assert tgt.max() < 8
    names = []
    for k, t in zip(ks, tgt):
        g += 1
        names.append(f'IRAVEN_test_{g:05d}.npz')
        index.append(f'{names[-1]}\t{cfg}\t{int(k)}\t{int(t)}')
    np.savez_compressed(os.path.join(a.out, f'iraven_{cfg}.npz'), image=img, target=tgt, name=np.array(names))
    manifest['iraven'][f'iraven_{cfg}'] = dict(n=len(names), first=names[0], last=names[-1],
                                               target_hist=np.bincount(tgt, minlength=8).tolist())
    print(cfg, len(names), names[0], names[-1], flush=True)
open(os.path.join(a.out, 'index.tsv'), 'w').write('\n'.join(index) + '\n')
assert g == 14000

# ---- PGM 5,000-puzzle check subset
want = [l.split('\t')[0].strip() for l in open(a.pgm_list) if l.strip() and not l.startswith('#')]
assert len(want) == 5000 and len(set(want)) == 5000
pos = {n: i for i, n in enumerate(want)}
img = np.zeros((5000, 16, 160, 160), np.uint8)
tgt = np.full(5000, 255, np.uint8)
for f in sorted(glob.glob(os.path.join(a.pgm_packs, 'pack*.npz'))):
    z = np.load(f)
    names = [str(n) for n in z['name']]
    hit = [(i, pos[n]) for i, n in enumerate(names) if n in pos]
    if hit:
        src, dst = zip(*hit)
        img[list(dst)] = z['image'][list(src)]
        tgt[list(dst)] = z['target'][list(src)]
    print(os.path.basename(f), len(hit), flush=True)
assert (tgt < 8).all(), 'some test5000 puzzles were not found'
for p in range(5):
    sl = slice(p * 1000, (p + 1) * 1000)
    np.savez_compressed(os.path.join(a.out, f'pgm5000_{p}.npz'), image=img[sl], target=tgt[sl], name=np.array(want[sl]))
    manifest['pgm'][f'pgm5000_{p}'] = dict(n=1000, first=want[sl][0], last=want[sl][-1])
json.dump(manifest, open(os.path.join(a.out, 'packs.json'), 'w'), indent=1)
print('done')
