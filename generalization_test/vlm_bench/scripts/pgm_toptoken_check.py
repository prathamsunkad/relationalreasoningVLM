"""Sanity check: on the LoRA bundle's own sample PGM puzzles, built with its own CandidateCollator and prompt, what is the
single most likely next token of the base model and of each adapter, and do the adapters still get the PGM answers right?
Tells a pipeline bug apart from vocabulary drift caused by training only the Yes-minus-No gap."""
import glob, sys
import numpy as np, torch
from pgmvlm.data import CandidateCollator
from pgmvlm.models import ScoreTokens, autocast_ctx, candidate_scores, load_adapter, load_base, to_model_inputs

base_id, lora, hybrid, samples = sys.argv[1:5]
files = sorted(glob.glob(samples + '/*.npz'))[:3]
for name, adapter in [('base', None), ('lora', lora), ('hybrid', hybrid)]:
    model, processor, family = load_base(base_id, device=torch.device('cpu'))
    if adapter:
        model = load_adapter(model, adapter)
    model.eval()
    st = ScoreTokens(processor.tokenizer)
    col = CandidateCollator(processor, family, True)
    for f in files:
        z = np.load(f); img = z['image'].reshape(16, 160, 160)
        b = col([dict(context=img[:8], candidates=img[8:], target=int(z['target']), file=f)])
        with torch.no_grad():
            s = candidate_scores(model, b, st, torch.device('cpu'), torch.bfloat16)[0]
            with autocast_ctx(torch.device('cpu'), torch.bfloat16):
                o = model(**to_model_inputs(b, torch.device('cpu'), torch.bfloat16), use_cache=False, logits_to_keep=1)
        tops = [processor.tokenizer.decode([int(t)]) for t in o.logits[:, -1].argmax(-1)]
        print(name, f.split('/')[-1], 'target', int(z['target']), 'pred', int(s.argmax()), 'top tokens', tops, flush=True)
