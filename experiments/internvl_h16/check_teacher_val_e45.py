"""Nov 30: does the frozen sa5 teacher, fed through the InternVL trainer's input path (contact-sheet crops,
pgmvlm.pretrained_relations.FrozenRelations), reproduce sa5's own val1000 accuracy (34.7% at epoch index 45)?
Gate for the H16 training chains. Writes runs/teacher_check_e45.json; exits 1 if accuracy is off by > 3 points."""
import json, sys
from pathlib import Path
import torch
H = Path('/home/hice1/psunkad3/scratch/relvlm_runs/ivl_h16')
sys.path.insert(0, str(H / 'source'))
from pgmvlm.datasets import read_manifest
from pgmvlm.pretrained_relations import FrozenRelations
from tools.train_pretrained_connectors import Images
plan = json.loads((H / 'runs/h16_e4_hybrid/plan.json').read_text())
val = read_manifest(plan['val_manifest'])
images = Images(val, plan, capacity=4)
t = FrozenRelations(plan['teacher_package'], plan['teacher_hashes'], device='cuda')
correct = 0
with torch.no_grad():
    for i, r in enumerate(val):
        panels = t.panels(images[r['id']])
        f, p = zip(*[t.encode_panel(x[None], reference=False) for x in panels])
        _, scores = t.score_features(torch.stack(f, 1), torch.stack(p, 1))
        target = 'ABCDEFGH'.index(r['answer'])
        correct += int(scores[0].argmax()) == target
        if i % 200 == 0: print(i, correct, flush=True)
acc = 100 * correct / len(val)
res = dict(questions=len(val), accuracy=acc, sa5_own_val=34.7, ok=abs(acc - 34.7) <= 3)
(H / 'runs/teacher_check_e45.json').write_text(json.dumps(res, indent=1)); print(res)
sys.exit(0 if res['ok'] else 1)
