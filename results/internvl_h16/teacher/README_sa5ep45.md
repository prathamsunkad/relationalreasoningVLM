Teacher package for H16-e4 on InternVL (Nov 30 18:4x; user: "use the current best (epoch 45) one and we can start the control as well").
Code files copied unchanged from teacher_sa5ep24 (= Yiran's slotabstractor-pgm20-2026-11-18-v1/pgm).
The two weight files carry the pgm20 names ONLY because pgmvlm/pretrained_relations.py hard-codes them. Contents are the 5% (sa5) models:
  weights/slot_ae_pgm20.pth.tar  = relvlm_runs/sa5/weights/slot_ae_pgm5.pth.tar (5% slot AE, unchanged from teacher_sa5ep24)
  weights/slot_abstractor_pgm_pgm20_1gpu_d24_lr8e-05_run0_best.pth.tar = sa5 ..._run0_best.pth.tar as of Nov 30 16:50
      (epoch index 45, val1000 34.7%; copied while sa5 training was paused between jobs). sa5_best_copy_1130.pth.tar = same file.
sha256 in SHA256SUMS.
