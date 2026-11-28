# Reader and KV-memory follow-ups

Epoch-4 interleaving and the two fusion arms retain priority. No reader or
KV-memory GPU job has been submitted. On November 28 the user selected the
original epoch-6 checkpoint only for these two follow-ups, after ending the
earlier comparison arms within approximately 5,000–6,000 updates.

## Recovered implementations

`pgmvlm/extensions/internvl_connectors.py` already adapts the original
`pretrained_connectors.py` mechanisms to native InternVL with a Qwen3 decoder.
Both use nine detached, 32-dimensional panel summaries **per candidate** from
the same frozen Slot Abstractor. These summaries already exist in the shared
panel-mean cache. Neither mechanism requires the separate spatial fusion cache,
teacher logits, classifier weights, or candidate-index embeddings.

| Mechanism | Connection | Initialization and constraint |
|---|---|---|
| Reader | After one decoder block, language states query a separate cross-attention over the nine relation summaries; project its output and add it to those states. | Zero output projection gives exact native behavior initially. Bound each correction to at most 10% of that token's native RMS. |
| KV memory | At one decoder attention block, projected relation keys/values compete with the native context in a joint softmax. Add a gated difference between joint and native attention. | Zero gate gives exact native behavior initially. Use native Q/K normalization, RoPE and output projection; relation keys occupy post-RoPE space. Bound the final correction to 10% of native attention-output RMS. |

Only positions after the image span receive corrections; earlier image tokens
are unchanged. These are different ways to expose relations to language states,
not a sweep over decoder depth. Full-prefix `use_cache=False` scoring is required.
The existing interface rejects padding and unsupported position overrides.

The installed InternVL3.5-1B-HF configuration has a 28-block Qwen3 decoder,
hidden width 1,024, 16 query heads, eight KV heads, and head dimension 128.
The existing connector defaults are width 256, eight reader heads, and decoder
index 8 (the ninth block). They yield **800,576** reader parameters and
**535,105** KV-memory parameters. Preserve these as explicit provisional values;
do not silently convert them into a new capacity or insertion-depth sweep.

## Selected follow-up plan (November 28)

1. **Starting adapter:** original epoch-6 only. Always use
   the standalone LoRA checkpoint and a fresh connector, never a trained
   interleaving/fusion connector.
2. **Training policy:** preserve the current interleaving/fusion comparison
   recipe: 500 connector-only updates, then connector plus existing LoRA.
   The base VLM and teacher remain frozen throughout. This is a stated
   implementation choice to keep the recipe comparable, not a new frozen-only
   sweep. The shared trainer now supports this schedule; the default historical
   install interface still rejects trainable LoRA unless explicitly enabled.
3. **Duration:** at most 6,000 optimizer updates per design (96,000 question
   exposures at global batch 16), or the existing conservative validation
   plateau rule, whichever comes first. Review progress at 5,000–5,500;
   preserve the minimum-CE checkpoint and stop unpromising runs rather than
   extending to a full 240k pass. This is an execution limit, not evidence of
   convergence. Preserve the original 15,000-update LR horizon for comparison.
4. **Order:** finish fusion from epochs 6 and 4, then reader on epoch 6,
   then KV memory on epoch 6. Prepare/test the two new mechanisms while fusion
   runs. Each needs its actual-weight correctness pilot before formal training;
   fit pilot and training reservations inside the remaining shared budget.

Preserve the fixed 240k subset/order, 1k validation
IDs, native completed-matrix images and prompt, Yes-minus-No candidate scores,
eight-way CE, global question batch 16, minimum validation-CE selection and the
authorized stopping/budget limits. New reader/KV-memory plans should explicitly
record the policy and checkpoint, rather than inheriting an ambiguous default.

## Verified and remaining work

`tests/test_internvl_connectors.py` passed locally on November 26 (two tests,
all three historical interfaces exercised with native tiny InternVL + frozen
LoRA). Checks cover exact initial/disabled native parity for reader/KV memory,
real connector updates, unchanged base/LoRA weights, candidate permutations,
causality and exact next-update replay. Local libraries were torch 2.5.1,
transformers 5.1.0 and peft 0.18.1. These are correctness results, not evidence
that either connector learns PGM or improves validation accuracy.

`relational/cached_reader_memory.py` now wraps the original controller for the
shared Run/DistributedRun path. The connector is saved separately from the VLM
and LoRA; native forwards outside a question context are unchanged. No relation
placeholder tokens are inserted. Both designs share the existing optimizer,
warmup/joint schedule, candidate CE, cache, checkpoint and stopping logic.

November 28 local tests additionally verify both mechanisms with real tiny
InternVL and trainable LoRA: exact initial/disabled native scores, connector-only
warmup, joint updates, frozen-base integrity, candidate permutations, cleanup,
disk/optimizer/RNG replay, and two-process versus serial gradients and next
updates. The distributed test initially stopped during restricted OpenMP shared
memory initialization, then passed with shared-memory access. These checks do
not establish production GPU correctness or PGM performance.

Next run the actual-weight pilot on the production GPU runtime,
checking teacher/cache identity, candidate permutations, disabled native parity,
frozen-weight integrity, finite gradients and real parameter changes. Submit
formal training only after those gates pass and earlier reservations release.
All pilot and formal allocations count against the same 96 GPU-hour envelope.
