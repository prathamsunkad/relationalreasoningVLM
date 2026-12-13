#!/usr/bin/env python3
"""Dec 10 (user: "yes restart them from the checkpoint"): resubmit lora_cv* chains that stopped when scratch hit
its 1M-file limit (Dec 8 ~00:00). Reuses the exact environment of each run's last Slurm job (sacct --env-vars), so
stage1.sbatch resumes from $RUNS/$TAG/state.pt with unchanged settings. Skips runs with final.pt or a live job."""
import subprocess, os, sys, shutil, time, json
RUNS = "/home/hice1/psunkad3/scratch/relvlm_runs"
KEYS = ["REPO", "SLOT", "TAG", "EPOCHS", "EXTRA", "SB_OPTS", "AUTO_RESUBMIT", "ATTEMPT", "MAX_ATTEMPTS",
        "TIME_LIMIT_MIN", "MODEL_ID"]
sh = lambda c: subprocess.run(c, shell=True, capture_output=True, text=True).stdout
live = set(sh("squeue -u $USER -h -o %j").split())
hist = [l.split("|") for l in sh("sacct -u $USER -S 2026-12-05T22:00 -X -n -P -o JobID,JobName,Submit").splitlines()]
tags = sorted({h[1] for h in hist if h[1].startswith("lora_cv")})
dry = "--dry" in sys.argv
for tag in tags:
    if os.path.exists(f"{RUNS}/{tag}/final.pt"): print(f"skip {tag}: finished"); continue
    if tag in live: print(f"skip {tag}: has a job"); continue
    if not os.path.exists(f"{RUNS}/{tag}/state.pt"): print(f"skip {tag}: NO state.pt"); continue
    last = max((h for h in hist if h[1] == tag and "." not in h[0]), key=lambda h: h[2])[0]
    env = {}
    for line in sh(f"sacct -j {last} --env-vars -n").splitlines():
        k, _, v = line.partition("=")
        if k in KEYS and k not in env: env[k] = v
    miss = [k for k in KEYS if k not in env]
    if miss or env["TAG"] != tag: print(f"skip {tag}: env from {last} incomplete {miss}"); continue
    cmd = ["sbatch", "--parsable", "--export=ALL"] + env["SB_OPTS"].split() + [f"{env['REPO']}/slurm/stage1.sbatch"]
    if dry: print(f"would submit {tag} (from job {last}, attempt {env['ATTEMPT']})"); continue
    jid = subprocess.run(cmd, env={**os.environ, **env}, capture_output=True, text=True, check=True).stdout.strip()
    subprocess.run(["scontrol", "update", f"JobId={jid}", "Nice=0"])
    q = f"{RUNS}/night_queue_2026-11-08.txt"
    shutil.copy(q, f"{RUNS}/.night_queue_backup_{time.strftime('%m%d_%H%M%S')}.txt")
    with open(q, "a") as f:
        f.write(f"{jid} {tag} resume from state.pt (env of job {last}, unchanged settings) (submitted "
                f"{time.strftime('%H:%M %b %-d')}: chain stopped Dec 8 when scratch hit 1M files; user Dec 10 "
                f"'yes restart them from the checkpoint')\n")
    print(f"submitted {jid} {tag} (from job {last})")
    time.sleep(1)
