"""CPU-only Fisher and varentropy ablation on cached full MATH trajectories."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

from ood_repro.evidence import evidence_drop


KEYS = ("angle_boundary", "fisher_normal", "fisher_radial", "norm", "shannon_top20")
FLOOR = 1e-12


def windows(x, width):
    width = min(width, len(x))
    prefix = np.vstack((np.zeros(x.shape[1]), np.cumsum(x, axis=0)))
    return (prefix[width:] - prefix[:-width]) / width


def fit_subset(model, row):
    if row["split"] != "fit":
        return False
    if model == "qwen25":
        return True
    key = hashlib.sha256(("selective-v1:" + row["question_hash"]).encode()).hexdigest()
    return int(key[:8], 16) % 2 == 1


def load(source, model):
    split = {"fit": [], "test": []}
    keys, tiny = Counter(), Counter()
    path = source / f"{model}-math"
    manifest = json.loads((path / "manifest.json").read_bytes())
    paths = sorted((path / "rows").glob("*.json"))
    assert manifest["complete"] and len(paths) == manifest["count"]
    for file in paths:
        row = json.loads(file.read_bytes())
        part = "test" if row["split"] == "test" else "fit" if fit_subset(model, row) else None
        if row["error"] is None or not row["token_scores"] or part is None:
            continue
        trace = row["token_scores"]
        scores = [t["scores"] for t in trace]
        for score in scores:
            keys.update(score.keys())
        x = np.asarray([[s[k] for k in KEYS] for s in scores])
        if not np.isfinite(x).all():
            raise ValueError(f"Nonfinite cache: {file}")
        angle, normal, radial, norm, shannon = x.T
        varstd = radial * norm
        ratio = radial / np.maximum(normal, FLOOR)
        tiny[part] += int((normal < FLOOR).sum())
        tiny[part + "_tokens"] += len(normal)
        geometry = np.column_stack((angle, normal, radial, varstd, ratio))
        w64 = windows(geometry, 64)
        means = geometry.mean(axis=0)
        mixed = np.r_[means[:2], w64[:, 2:].max(axis=0)]
        drop = evidence_drop(shannon)[0]
        joint = {w: windows(geometry[:, :4], w) for w in (64, 128)} if model == "qwen3" else {}
        blocks = geometry[:len(x)//16*16, 2:4].reshape(-1, 16, 2)
        block16 = blocks.mean(axis=1).max(axis=0) if len(blocks) else geometry[:, 2:4].mean(axis=0)
        split[part].append((row["id"], row["error"], means, mixed, drop, joint, block16))
    return split, dict(source_signature=manifest["signature"], cached_score_fields=dict(keys), ratio_floor=dict(tiny))


def run(source, model, draws):
    split, info = load(source, model)
    fit, test = split["fit"], split["test"]
    yf, yt = (np.array([r[1] for r in part], dtype=bool) for part in (fit, test))
    info["counts"] = dict(fit=len(yf), fit_errors=int(yf.sum()), test=len(yt), test_errors=int(yt.sum()))
    print(model, info["counts"], flush=True)
    means = np.array([r[2] for r in test])
    mixed = np.array([r[3] for r in test])
    scores = {"shannon_drop": np.array([r[4] for r in test]), "ratio_mean": means[:, 4],
              "ratio_w64": mixed[:, 4]}
    for label, column in (("radial", 2), ("varstd", 3)):
        cols = [0, 1, column]
        mixed_fit = np.array([r[3][cols] for r in fit])
        scaler = StandardScaler().fit(mixed_fit)
        mf, mt = scaler.transform(mixed_fit), scaler.transform(mixed[:, cols])
        clf = LogisticRegression(max_iter=500).fit(mf, yf)
        scores[f"mixed64_learned/{label}"] = clf.decision_function(mt)
        scores[f"mixed64_fixed/{label}"] = mt @ np.array([1., -1., 1.])
        scores[f"mean/{label}"] = means[:, column]
        scores[f"w64/{label}"] = mixed[:, column]
        for win in ("w64", "block16"):
            offset = column - 2
            def pair(rows):
                return [[r[4], r[3][column] if win == "w64" else r[6][offset]] for r in rows]
            scores[f"shannon_{win}/{label}"] = StandardScaler().fit(pair(fit)).transform(pair(test)).mean(axis=1)
        if model == "qwen3":
            mean_fit = np.array([r[2][cols] for r in fit])
            scaler = StandardScaler().fit(mean_fit)
            clf = LogisticRegression(max_iter=500).fit(scaler.transform(mean_fit), yf)
            for width in (64, 128):
                scores[f"joint{width}/{label}"] = np.array([
                    clf.decision_function(scaler.transform(r[5][width][:, cols])).max() for r in test])
    reference = "mixed64_fixed/radial" if model == "qwen25" else "joint128/radial"
    pairs = [(k, k.replace("/varstd", "/radial")) for k in scores if k.endswith("/varstd")]
    pairs = [(a, b) for a, b in pairs if a.split("/")[0] not in {"mean", "w64"}]
    pairs += [("ratio_mean", reference), ("ratio_w64", reference),
              ("shannon_w64/varstd", "shannon_drop"), ("shannon_w64/radial", "shannon_drop")]
    metrics = {"auroc": roc_auc_score, "ap": average_precision_score}
    summary = {k: {name: float(fn(yt, val)) for name, fn in metrics.items()} for k, val in scores.items()}
    groups = [np.flatnonzero(yt == v) for v in (False, True)]
    rng = np.random.default_rng(42)
    needed = sorted({x for pair in pairs for x in pair})
    draws_by_metric = {k: {m: [] for m in metrics} for k in needed}
    for _ in range(draws):
        index = np.concatenate([rng.choice(g, len(g), replace=True) for g in groups])
        labels = yt[index]
        for name in needed:
            pred = scores[name][index]
            for metric, fn in metrics.items():
                draws_by_metric[name][metric].append(fn(labels, pred))
    paired = {}
    for a, b in pairs:
        paired[f"{a} vs {b}"] = {metric: dict(delta=summary[a][metric] - summary[b][metric],
            ci95=np.quantile(np.array(draws_by_metric[a][metric]) - draws_by_metric[b][metric],
                             [.025, .975]).tolist()) for metric in metrics}
    return dict(**info, reference=reference, metrics=summary, paired=paired)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--draws", type=int, default=1000)
    args = parser.parse_args()
    if args.draws < 1:
        parser.error("--draws must be positive")
    for model in ("qwen25", "qwen3"):
        result = run(args.source, model, args.draws)
        out = args.output / f"{model}.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
        for key, val in result["metrics"].items():
            print(f"{model} {key:27s} {100*val['auroc']:.2f} / {100*val['ap']:.2f}", flush=True)


if __name__ == "__main__":
    main()
