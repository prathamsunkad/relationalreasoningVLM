Teacher package for H16 on InternVL (Nov 30). Code files copied unchanged from Yiran's slotabstractor-pgm20-2026-11-18-v1/pgm.
The two weight files carry the pgm20 names ONLY because pgmvlm/pretrained_relations.py hard-codes them. Contents are the 5% (sa5) models:
  weights/slot_ae_pgm20.pth.tar  = relvlm_runs/sa5/weights/slot_ae_pgm5.pth.tar (5% slot AE)
  weights/slot_abstractor_pgm_pgm20_1gpu_d24_lr8e-05_run0_best.pth.tar = sa5 ..._run0_ep25.pth.tar (= best as of Nov 30 08:47; epoch index 24, val1000 30.6%)
sha256 in SHA256SUMS.
