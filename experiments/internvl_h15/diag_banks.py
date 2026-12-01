"""Nov 25 diagnostic: Yiran's cached Slot Abstractor banks (plan cache_output, used for validation in training)
vs banks computed fresh by FrozenRelations for the same validation questions. Prints max |difference| per question."""
import json, sys
import torch
from PIL import Image
sys.path.insert(0, sys.argv[1])
from pgmvlm.datasets import read_manifest
from pgmvlm.pretrained_relations import FrozenRelations
from tools.train_pretrained_connectors import Banks
from tools.input_representation_pilot import resolve_image
plan = json.load(open(sys.argv[2])); pkg = sys.argv[3]
full_val = read_manifest(plan['val_manifest']); val = full_val[:20]
banks = Banks(plan['cache_output'], read_manifest(plan['train_manifest']) + full_val, plan, capacity=4)
teacher = FrozenRelations(pkg, plan['teacher_hashes'], device='cuda')
for k, row in enumerate(val):
    cached = banks[row['id']]
    cached = cached[0] if isinstance(cached, (tuple, list)) else cached
    with Image.open(resolve_image(row, plan)) as im:
        fresh = teacher.extract(im.convert('RGB'), row['id'], plan['teacher_seed'], verify=not teacher.parity_verified)
    c = cached.reshape(-1).float(); f = fresh.reshape(-1).float()
    print(row['id'], tuple(cached.shape), tuple(fresh.shape), 'max|diff|', float((c - f).abs().max()), 'max|value|', float(c.abs().max()), flush=True)
