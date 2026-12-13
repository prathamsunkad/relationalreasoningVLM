"""Zero-shot standard VLM benchmarks for InternVL3.5-1B: the base model, the PGM LoRA (ep6) and the hybrid H15's LoRA.

Tasks (pinned in data/SOURCES.txt and data/SHA256SUMS):
  pope_adversarial / pope_popular / pope_random   POPE object hallucination, 3,000 yes/no questions each (COCO val)
  mmbench11   MMBench v1.1 EN dev, from mm-eval/MMBench-V11 (a third-party repackaging of VLMEvalKit's MMBench_DEV_EN_V11
              with its circular copies). Scored with CircularEval, as the InternVL3.5 paper's VLMEvalKit numbers are: a
              question counts as right only if every rotated copy of it is right. The single-pass score (original
              option order) is kept too.
  mmstar      MMStar, 1,500 multiple-choice questions (the authors' Lin-Chen/MMStar parquet; options are in the question)
  ai2d        AI2D test, 3,088 diagram multiple-choice questions (4 options)

Every model gets the same image, the same prompt and the same scoring:
  - image: InternVL's own processor, crop_to_patches=True (dynamic tiles, as the PGM LoRA was trained and tested with);
  - prompt: one user turn with the image and the text, InternVL's chat template, add_generation_prompt=True;
      multiple choice: [hint]\n question \n A. ... \n B. ... \n "Answer with the option's letter from the given choices directly."
      POPE:            question \n "Answer the question using a single word or phrase."
  - score: the next-token logits at the first answer position, read in fp32 from the final hidden state (as the bundles do).
      multiple choice: the prediction is the option letter with the highest logit, among the valid letters only;
      POPE: yes if logsumexp(logit "Yes", "yes") > logsumexp(logit "No", "no").
    No sampling, no generation, no answer parsing, so the result is deterministic. Each record also keeps the single
    most likely token over the whole vocabulary, to show whether the model still answers in the asked format.
Models:
  base    InternVL3_5-1B-HF, no adapter
  lora    + pgm-lora-v1/adapters/internvl35_1b_pgm_ep6
  hybrid  + ivl_h15_ep6_hybrid/checkpoint (its LoRA adapter). These tasks have no PGM puzzle for the Slot Abstractor to
          read, so the relation branch is not used: no <|rel|> placeholder, plain prompt, i.e. the hybrid's language model.

  python bench_eval.py --task mmstar --model lora --data DIR --out out.json [--limit N]
"""
import argparse
import glob
import re
import io
import json
import os
import time

import pyarrow.parquet as pq
import torch
from PIL import Image

from pgmvlm.models import autocast_ctx, load_adapter, load_base, to_model_inputs

ap = argparse.ArgumentParser()
ap.add_argument('--task', required=True,
                choices=['pope_adversarial', 'pope_popular', 'pope_random', 'mmbench11', 'mmstar', 'ai2d'])
ap.add_argument('--model', required=True, choices=['base', 'lora', 'hybrid'])
ap.add_argument('--base', required=True)
ap.add_argument('--lora_adapter', required=True)
ap.add_argument('--hybrid_adapter', required=True)
ap.add_argument('--data', required=True)
ap.add_argument('--limit', type=int, default=0)
ap.add_argument('--device', default='cuda', help='cuda, or cpu for a quick pipeline check')
ap.add_argument('--out', required=True)
a = ap.parse_args()

LETTERS = 'ABCDE'
MC_SUFFIX = "Answer with the option's letter from the given choices directly."
YN_SUFFIX = 'Answer the question using a single word or phrase.'


def present(x):
    return x is not None and str(x).strip() not in ('', 'nan', 'None')


def img_bytes(x):
    """Image cell -> encoded bytes: a datasets Image struct {'bytes', 'path'} or the raw bytes themselves."""
    b = x['bytes'] if isinstance(x, dict) else x
    assert isinstance(b, (bytes, bytearray)) and b, type(x)
    return bytes(b)


def table(pattern):
    files = sorted(glob.glob(os.path.join(a.data, pattern)))
    assert files, pattern
    rows = []
    for f in files:
        rows += pq.read_table(f).to_pylist()
    return rows


def mc_text(hint, question, options):
    lines = ([hint.strip()] if present(hint) else []) + [question.strip()]
    lines += [f'{LETTERS[i]}. {str(o).strip()}' for i, o in enumerate(options)]
    return '\n'.join(lines + [MC_SUFFIX])


def items():
    """-> list of dict(id, image_bytes, text, kind, n_opt, target, category)."""
    out = []
    if a.task.startswith('pope_'):
        cat = a.task.split('_', 1)[1]
        for r in table('pope/test-*.parquet'):
            if r['category'] != cat:
                continue
            out.append(dict(id=f"{cat}/{r['question_id']}", image=img_bytes(r['image']), kind='yesno',
                            text=r['question'].strip() + '\n' + YN_SUFFIX, target=r['answer'].strip().lower(),
                            category=cat))
        assert len(out) == 3000, len(out)
    elif a.task == 'mmbench11':
        # mm-eval/MMBench-V11 en/dev: VLMEvalKit's MMBench_DEV_EN_V11 rows, including its circular copies.
        # source_index = question + 1,000,000 * rotation (rotation 0 = the original option order).
        for r in table('mmbench11/dev-*.parquet'):
            m = json.loads(r['messages'])
            assert len(m) == 1 and len(r['media']) == 1 and r['question_type'] == 'mcq', r['id']
            m = m[0]
            opts = [m['options'][L] for L in 'ABCD' if present(m['options'].get(L))]
            si = int(r['source_index'])
            out.append(dict(id=r['source_index'], group=str(si % 1_000_000), rot=si // 1_000_000,
                            image=img_bytes(r['media'][0]), kind='mc', n_opt=len(opts),
                            text=mc_text(m.get('hint'), m['question'], opts), target='ABCD'.index(r['answer'].strip()),
                            category=r['l2_category']))
        roots = {it['group'] for it in out if it['rot'] == 0}
        assert roots == {it['group'] for it in out}, 'some circular copies have no original question'
        out.sort(key=lambda it: (int(it['group']), it['rot']))
    elif a.task == 'mmstar':
        for r in table('mmstar/*.parquet'):
            q = r['question'].strip()
            # two option styles occur: "Options: A: x, B: y, ..." and "Choices:\n(A) x\n(B) y ..."
            letters = re.findall(r'(?:Options:\s*|,\s)([A-E]):\s', q) or re.findall(r'(?m)^\(([A-E])\)\s', q)
            n = len(letters)
            assert n >= 2 and letters == list(LETTERS[:n]), (r['index'], letters, q[-300:])
            out.append(dict(id=str(r['index']), image=img_bytes(r['image']), kind='mc', n_opt=n, text=q + '\n' + MC_SUFFIX,
                            target=LETTERS.index(r['answer'].strip()), category=r['category']))
        assert len(out) == 1500, len(out)
    elif a.task == 'ai2d':
        for i, r in enumerate(table('ai2d/test-*.parquet')):
            out.append(dict(id=str(i), image=img_bytes(r['image']), kind='mc', n_opt=len(r['options']),
                            text=mc_text(None, r['question'], r['options']), target=int(r['answer']), category='ai2d'))
    for it in out:
        assert it['kind'] == 'yesno' or (2 <= it['n_opt'] <= 5 and 0 <= it['target'] < it['n_opt']), (it['id'], it['n_opt'], it['target'])
    return out


data = items()
if a.limit:
    data = data[:a.limit]
device, dtype = torch.device(a.device), torch.bfloat16
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
model, processor, family = load_base(a.base, device=device)
assert family == 'internvl'
adapter = {'base': None, 'lora': a.lora_adapter, 'hybrid': a.hybrid_adapter}[a.model]
if adapter:
    model = load_adapter(model, adapter, trainable=False)
model.eval()
tok = processor.tokenizer


def first_id(s):
    ids = tok(s, add_special_tokens=False)['input_ids']
    assert len(ids) == 1, (s, ids)
    return ids[0]


letter_ids = [first_id(L) for L in LETTERS]
yes_ids, no_ids = [first_id('Yes'), first_id('yes')], [first_id('No'), first_id('no')]
assert len(set(letter_ids)) == 5 and len(set(yes_ids + no_ids)) == 4
head = model.get_output_embeddings()
W = head.weight.float()


def readout(it):
    msgs = [{'role': 'user', 'content': [{'type': 'image'}, {'type': 'text', 'text': it['text']}]}]
    text = processor.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
    with Image.open(io.BytesIO(it['image'])) as im:
        img = im.convert('RGB')
    batch = dict(processor(text=[text], images=[img], return_tensors='pt', crop_to_patches=True))
    inputs = to_model_inputs(batch, device, dtype)
    with torch.no_grad(), autocast_ctx(device, dtype):
        o = model(**inputs, use_cache=False, logits_to_keep=1, output_hidden_states=True)
    h = o.hidden_states[-1][0, -1].float()
    top = int(o.logits[0, -1].argmax())
    with torch.no_grad():
        def logit(ids):
            z = W[ids] @ h
            if getattr(head, 'bias', None) is not None:
                z = z + head.bias[ids].float()
            return z
        if it['kind'] == 'mc':
            s = logit(letter_ids[:it['n_opt']]).cpu()
            pred = int(s.argmax())
            fmt = top in letter_ids[:it['n_opt']]
            return dict(scores=[round(float(x), 4) for x in s], pred=pred, correct=pred == it['target'],
                        top_token=tok.decode([top]), in_format=fmt, n_tokens=int(inputs['input_ids'].shape[1]))
        y, n = torch.logsumexp(logit(yes_ids), 0), torch.logsumexp(logit(no_ids), 0)
        pred = 'yes' if float(y - n) > 0 else 'no'
        return dict(score=round(float(y - n), 4), pred=pred, correct=pred == it['target'], top_token=tok.decode([top]),
                    in_format=top in yes_ids + no_ids, n_tokens=int(inputs['input_ids'].shape[1]))


recs, t0 = [], time.time()
for i, it in enumerate(data):
    r = readout(it)
    recs.append(dict(id=it['id'], target=it['target'], category=it['category'],
                     **{k: it[k] for k in ('group', 'rot') if k in it}, **r))
    if (i + 1) % 250 == 0 or i + 1 == len(data):
        acc = sum(x['correct'] for x in recs) / len(recs)
        print(f'{i + 1}/{len(data)} acc {acc:.4f} ({time.time() - t0:.0f}s)', flush=True)

n = len(recs)
k = sum(r['correct'] for r in recs)
summ = dict(task=a.task, model=a.model, adapter=adapter, count=n, accuracy=k / n,
            in_format=sum(r['in_format'] for r in recs) / n, seconds=time.time() - t0,
            gpu=torch.cuda.get_device_name(0) if device.type == 'cuda' else 'cpu')
if recs and 'group' in recs[0]:
    groups = {}
    for r in recs:
        groups.setdefault(r['group'], []).append(r['correct'])
    single = [r['correct'] for r in recs if r['rot'] == 0]
    summ.update(accuracy_per_rotation=k / n, accuracy_single=sum(single) / len(single),
                accuracy_circular=sum(all(v) for v in groups.values()) / len(groups), questions=len(groups))
    summ['accuracy'] = summ['accuracy_circular']
if data and data[0]['kind'] == 'yesno':
    tp = sum(r['pred'] == 'yes' and r['target'] == 'yes' for r in recs)
    fp = sum(r['pred'] == 'yes' and r['target'] == 'no' for r in recs)
    fn = sum(r['pred'] == 'no' and r['target'] == 'yes' for r in recs)
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    summ.update(precision=prec, recall=rec, f1=2 * prec * rec / (prec + rec) if prec + rec else 0.0,
                yes_ratio=sum(r['pred'] == 'yes' for r in recs) / n)
os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
json.dump(dict(summary=summ, records=recs), open(a.out, 'w'))
print(json.dumps(summ))
