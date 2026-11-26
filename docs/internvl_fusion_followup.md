# InternVL fusion follow-up

Status: shared trainer and CPU checks implemented; production-weight GPU pilot
and formal training are not yet submitted. Existing epoch-4 interleaving keeps
priority. These changes do not modify its immutable source or checkpoints.

## Connection

The same frozen shared Slot Abstractor supplies 32-dimensional, unpooled
post-reasoning symbols for 16 slots in each of nine panels, separately for each
candidate. Read-only Q/K hooks recover its final softmax-over-slots spatial masks
and verify that normalization reproduces the encoder's returned slot weights.
The pooled symbols must also reproduce the historical panel-mean feature bank.
No teacher answer scores enter the connector.

`relational/cached_fusion.py` uses the teammate repository's fusion operations:
form each panel's spatial symbol map, bilinearly sample at the native visual
token locations, then apply `Linear(32,d_LLM) → GELU → Linear(d_LLM,d_LLM)`.
Match the projected relation vector's RMS to the native visual vector and mix
as `lambda * visual + (1-lambda) * relation`. Lambda is learned and starts at
0.9. Tokens outside panel boxes retain their original values.

Fusion adds no sequence tokens or `Relational summary:` text. The candidate
prompt and Yes-minus-No scoring remain native. Each question contains eight
completed 520×520 matrices with 160×160 panels and 10-pixel gaps; the existing
processor retains `crop_to_patches=True`. The runner requires eight native
448×448 tiles and a 16×16 merged visual grid. Unexpected tiling fails the pilot
instead of silently changing preprocessing.

## Training and evidence

Start each arm from its original epoch-6 or epoch-4 InternVL LoRA checkpoint
and a fresh fusion connector. Freeze the VLM base and Slot Abstractor. Train the
connector alone for 500 updates, then connector plus the existing LoRA. Keep the
same 240k training questions, their fixed order, 1k validation IDs and global
batch of 16. Connector/LoRA peak rates are 1e-4/2e-5 with the existing 50-update
connector warmup and cosine decay to 10%; weight decay is 0.01. Use the existing
500-update validation interval, minimum-CE selection and conservative stopping
rule, at most one pass. No benchmark test is included.

Both connections use `tools/train_distributed_interleave.py`; its historical
filename is retained to avoid duplicating training and checkpoint logic. Fusion
plans explicitly set `connector_design="fusion"` and
`protocol={"crop_to_patches":true,"relation_tokens":0,"rel_mode":"fusion",...}`.
The existing allocation dispatcher runs epoch-6 then epoch-4 plans. A separate
fusion campaign and successful matching pilot receipts are required.

CPU checks cover native InternVL forward parity, candidate permutations, frozen
weights, real connector/LoRA updates, identical serial/distributed updates, and
exact next-update replay through production checkpoint saving. The external
teacher extraction test uses its actual source at reduced resolution/depth with
random weights; production weights and full resolution remain a GPU pilot gate.

## Spatial cache and resources

The panel-mean cache cannot reconstruct spatial masks. Preserve it and use a
separate `incremental_cache` destination for fusion. `BoundedSpatialRelations`
stores detached FP32 `[1,8,256,32]` samples for the first 60k training questions
plus all 1k validation questions, in 64-question shards. Other questions are
computed on demand: **cache capacity does not reduce the 240k training pool**.
Raw 80×80 masks are never persisted. Model checkpoint epochs can share these
features because the teacher and geometry are unchanged.

The default byte ceiling is 20 GiB, with a separate 8 GiB checkpoint reserve
plus working space. Immutable generations have checksums and process-safe
publication; the exact byte check includes old/new generations coexisting.
Teacher, source, image-manifest and geometry identities are frozen in the cache
contract. The completed bounded cache is labeled `BOUNDED_CACHE.json`, never
misrepresented as a full-240k feature cache.

Pilot limits remain two H200s for 30 minutes; formal allocations remain two
H200s for four hours. Pilot and training reservations count against the existing
96 GPU-hour envelope. No formal follow-up can consume budget still reserved by
the current interleaving queue. Recalculate actual remaining budget and use
measured pilot throughput before submission.

## Focused local checks

With the project test dependencies installed:

```bash
PYTHONPATH=.:tests:relational python -m pytest \
  tests/test_fusion_training.py tests/test_cached_training_resume.py \
  tests/test_cached_fusion.py tests/test_spatial_cache.py \
  tests/test_distributed_interleave_resume.py

PGM_REFERENCE_SOURCE=/path/to/shared-package/pgm/slot_abstractor_pgm.py \
  PYTHONPATH=.:tests:relational python -m unittest test_spatial_relations -v
```

Distributed CPU tests require shared memory and local process communication.
GPU pilots must use the production runtime; CPU correctness does not establish
performance, convergence, or superiority to score averaging.
