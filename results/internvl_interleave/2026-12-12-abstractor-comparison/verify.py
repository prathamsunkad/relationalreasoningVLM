"""Check archived run logs and paired validation results with the Python standard library."""
from pathlib import Path
import gzip
import hashlib
import json
import math

ROOT = Path(__file__).resolve().parent
CONTROL = ROOT.parent / "2026-11-25-average-control"
RUNS = {"Frozen": ROOT / "records/frozen/epoch6", "Trainable": ROOT / "records/trainable/train"}


def read(path):
    data = path.read_bytes()
    return gzip.decompress(data) if path.suffix == ".gz" else data


def rows(path):
    return [json.loads(line) for line in read(path).splitlines() if line]


def check_archive():
    manifest = json.loads((ROOT / "PROVENANCE.json").read_bytes())
    assert set(manifest["files"]) == {
        p.relative_to(ROOT).as_posix() for p in (ROOT / "records").rglob("*") if p.is_file()
    }
    for rel, hashes in manifest["files"].items():
        file = ROOT / rel
        assert hashlib.sha256(file.read_bytes()).hexdigest() == hashes["archive_sha256"], rel
        assert hashlib.sha256(read(file)).hexdigest() == hashes["source_sha256"], rel
    for file in json.loads((CONTROL / "PROVENANCE.json").read_bytes())["files"]:
        assert hashlib.sha256((CONTROL / file["path"]).read_bytes()).hexdigest() == file["sha256"]
    print(f'Verified {len(manifest["files"])} campaign records and the averaging archive.')


def score(logits, target):
    """Return top-1 answer and negative log likelihood, normalizing all eight scores."""
    assert len(logits) == 8 and all(map(math.isfinite, logits)) and 0 <= target < 8
    best = max(range(8), key=logits.__getitem__)
    offset = logits[best]
    return best, offset - logits[target] + math.log(sum(math.exp(x - offset) for x in logits))


def average_control():
    data = CONTROL / "records/output"
    report = json.loads((data / "summary.json").read_bytes())
    assert report["split"] == "validation" and report["complete"] and not report["benchmark_test"]
    ref = report["metrics"]["average_log_probability"]
    results, losses = {}, []
    for r in rows(data / "predictions.jsonl.gz"):
        # Averaging logits gives the same normalized scores as averaging log probabilities.
        logits = [(x + y) / 2 for x, y in zip(r["lora_scores"], r["abstractor_scores"])]
        answer, loss = score(logits, r["target"])
        assert r["id"] not in results
        results[r["id"]] = (r["target"], answer == r["target"])
        losses.append(loss)
    assert len(results) == ref["count"] == 1000
    assert sum(correct for _, correct in results.values()) / len(results) == ref["accuracy"]
    assert abs(sum(losses) / len(results) - ref["loss"]) < 1e-9
    return ref, results


def compare(path, point, control):
    saved = json.loads(read(path))
    assert all(saved[k] == point[k] for k in ("count", "update", "complete", "loss", "accuracy"))
    preds = saved["predictions"]
    assert len(preds) == len(control) and {p["id"] for p in preds} == set(control)
    wins = misses = correct = 0
    losses = []
    for p in preds:
        target, avg_ok = control[p["id"]]
        assert p["target"] == target
        answer, loss = score(p["scores"], target)
        assert answer == p["prediction"] and (answer == target) == p["correct"]
        wins += p["correct"] and not avg_ok
        misses += avg_ok and not p["correct"]
        correct += p["correct"]
        losses.append(loss)
    assert correct / len(preds) == point["accuracy"]
    assert abs(sum(losses) / len(preds) - point["loss"]) < 1e-6
    n = wins + misses
    p = min(1., 2 * sum(math.comb(n, i) for i in range(min(wins, misses) + 1)) / 2**n)
    return {"hybrid_only": wins, "average_only": misses, "exact_mcnemar_p": p}


def verified_data():
    check_archive()
    baseline, control = average_control()
    curves, paired, plans = {}, {}, []
    for name, folder in RUNS.items():
        plan = json.loads((folder / "config.json").read_bytes())["plan"]
        plans.append(plan)
        assert plan["checkpoint_epoch"] == 6 and not plan["benchmark_test"]
        assert plan["teacher_frozen"] == (name == "Frozen")
        summary = json.loads((folder / "summary.json").read_bytes())
        steps = rows(folder / "learning-curve.jsonl.gz")
        assert len(steps) == summary["update"]
        assert all((s["update"], s["examples"]) == (i, 16 * i) for i, s in enumerate(steps, 1))
        curve = curves[name] = rows(folder / "validation-curve.jsonl.gz")
        assert all(r["complete"] and r["expected"] == r["count"] == len(control) for r in curve)
        assert [r["update"] for r in curve] == list(range(0, len(steps) + 1, 500))
        best = min(curve, key=lambda r: r["loss"])
        assert best["loss"] == summary["best_loss"]
        paired[name] = {}
        for tag, r in (("best", best), ("latest", curve[-1])):
            stats = compare(folder / f"validation-{tag}.json.gz", r, control)
            paired[name][tag] = {"update": r["update"], **stats}
            print(f'{name} {tag} at {r["update"]:,}  {r["accuracy"]:.1%}  CE {r["loss"]:.4f}  {stats}')
    for key in ("train_manifest_sha256", "full_train_manifest_sha256", "val_manifest_sha256",
                "model", "adapter_hashes", "teacher_hashes", "protocol", "initialization_seed"):
        assert plans[0][key] == plans[1][key], key
    print(f'Averaging  {baseline["accuracy"]:.1%}  CE {baseline["loss"]:.4f}')
    return curves, baseline, paired


if __name__ == "__main__":
    verified_data()
