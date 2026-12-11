"""Score the standalone 20% Slot Abstractor on a folder of PGM-format .npz puzzles.

Uses the hybrid bundle's own code, unchanged, so the Slot Abstractor sees exactly what the hybrid's frozen branch sees:
  - tools/eval_interleave_checkpoint.npz_question pastes the 16 panels into the 700x1016 sheet (lossless round trip);
  - pgmvlm.pretrained_relations.FrozenRelations loads the package (sha256-checked against the hybrid's plan), crops
    the panels with layout.json, scales them to [-1, 1] at 80x80, encodes them with the frozen slot autoencoder
    (seeded per puzzle and panel), and runs the Abstractor. extract() returns the relation bank; the Slot
    Abstractor's own 8 candidate scores are mlp_head(bank.mean(2)), which score_features() asserts equals its output.
The puzzle id used for seeding is the hybrid tool's: 'pgm/neutral/test/' + the number in the file name. With
--seeds starting at the plan's teacher_seed (20261123), the first seed is exactly the hybrid's branch. The slot
initialisation is random, so extra seeds measure that variance.

  python sa_eval.py --hybrid DIR --npz_root DIR --list names.txt --seeds 20261123 0 1 --out out.json
"""
import argparse
import json
import sys
import time
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument('--hybrid', required=True, help='the ivl_h15_ep6_hybrid folder')
ap.add_argument('--npz_root', required=True)
ap.add_argument('--list', required=True)
ap.add_argument('--seeds', type=int, nargs='+', default=[20261123])
ap.add_argument('--limit', type=int, default=0)
ap.add_argument('--out', required=True)
a = ap.parse_args()

H = Path(a.hybrid)
sys.path.insert(0, str(H / 'code/source'))
sys.path.insert(0, str(H / 'code/source/relational'))
import torch  # noqa: E402
from tools.eval_interleave_checkpoint import npz_question  # noqa: E402
from pgmvlm.pretrained_relations import FrozenRelations  # noqa: E402

plan = json.load(open(H / 'plan/ep6-plan.json'))
device = torch.device('cuda')
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
teacher = FrozenRelations(H / 'slot_abstractor_pgm20', plan['teacher_hashes'], device=device)
names = [l.split('\t')[0].strip() for l in open(a.list) if l.strip() and not l.startswith('#')]
if a.limit:
    names = names[:a.limit]
records, t0 = [], time.time()
for i, name in enumerate(names):
    item, sheet = npz_question(Path(a.npz_root) / name)
    qid = 'pgm/neutral/test/' + name.split('_')[-1].split('.')[0]
    rec = dict(file=name, target=item['target'], scores={}, pred={}, correct={})
    for seed in a.seeds:
        bank = teacher.extract(sheet, qid, seed, verify=not teacher.parity_verified)
        with torch.no_grad():
            s = teacher.scorer.abstractors.mlp_head(bank.to(device).float().mean(2)).squeeze(-1)[0].float().cpu()
        p = int(s.argmax())
        rec['scores'][str(seed)] = [round(float(x), 5) for x in s]
        rec['pred'][str(seed)] = p
        rec['correct'][str(seed)] = p == item['target']
    records.append(rec)
    if (i + 1) % 250 == 0:
        accs = {s: sum(r['correct'][str(s)] for r in records) / len(records) for s in a.seeds}
        print(f'{i + 1}/{len(names)} acc {accs} ({time.time() - t0:.0f}s)', flush=True)
summary = dict(count=len(records), seeds=a.seeds, seconds=time.time() - t0,
               accuracy={str(s): sum(r['correct'][str(s)] for r in records) / len(records) for s in a.seeds},
               parity_verified=teacher.parity_verified)
Path(a.out).parent.mkdir(parents=True, exist_ok=True)
json.dump(dict(summary=summary, predictions=records), open(a.out, 'w'))
print(json.dumps(summary))
