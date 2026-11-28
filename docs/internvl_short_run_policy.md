# Short connector comparison policy — November 28

The user prioritized finishing the interleaving/fusion comparisons quickly
and then trying the two different connector mechanisms on epoch 6 only.

| Stage | Starting LoRA | Execution |
|---|---|---|
| Interleaving | Epochs 6 and 4 | Already terminal; do not restart. |
| Fusion | Epoch 6, then epoch 4 | End epoch 6 at its clean 5,413-update boundary; cap epoch 4 at 6,000 updates, or stop earlier by the existing plateau rule. |
| Reader, then KV memory | Original epoch 6 only | Fresh connector per design, correctness pilot first; up to 6,000 updates each within the remaining budget. |

At global batch 16, 5,000–6,000 updates correspond to 80,000–96,000 question
exposures, or 33.33–40% of the fixed 240k training pool (6.67–8% of the official
1.2M training split). The starting models have their own prior training history.
These counts describe additional connector-training exposure only.

The cap is an operational decision, not a claim of convergence. Keep full
1,000-question validation at 500-update intervals and at the cap; select minimum
validation CE, and retain both selected and last checkpoints. A partial final
validation must resume before the arm is considered complete. Do not publish a
full-pass cache-completion marker at the cap. Keep the existing LR horizon,
optimizer, data order, warmup, trainability and conservative plateau rule.

`campaign.json.execution_limits.max_updates` is passed to formal children as
`--max-updates`. It never truncates correctness pilots or changes checkpoint
identity. `full_pass_complete=false` and `stop_reason=update_cap` distinguish
capped completion from a full epoch. A manually ended allocation records
`stop_reason=user_requested_priority_switch`, with its original records backed
up before adding terminal status. Deployed source/config versions and transition
receipts are retained; queued allocations use a verified runtime revision.

No earlier LoRA checkpoints or extra epochs are part of this plan. Reader/KV
integration must preserve the fixed candidate-scoring protocol and complete the
tests described in `internvl_reader_memory_followup.md`. Compare epoch-6 arms
against the existing matched validation averaging result; never silently use
epoch-6 standalone scores as an epoch-4 control. No benchmark test is authorized
by this revision. The shared 96 GPU-hour ceiling remains in force.
