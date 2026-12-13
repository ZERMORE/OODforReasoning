"""Offline full-coverage baselines from full-math-fisher-v1 (no model required)."""
import argparse
import hashlib
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm

from ood_repro.data import digest
from ood_repro.evidence import evidence_drop
from ood_repro.study_io import file_hash, independent_output, check_record
from .run import read, write
from .subspace_plan import difficulty, stratified
from .subspace_analysis import table, metrics


def fold_of(q):
    return int(digest(["fs-fold", q])[:8], 16) % 5


def windows(x, k):
    w = min(len(x), k)
    prefix = np.vstack((np.zeros(x.shape[1]), np.cumsum(x, axis=0)))
    return (prefix[w:] - prefix[:-w]) / w


def extract(root):
    manifest = read(root / "manifest.json")
    files = sorted((root / "rows").glob("*.json"))
    cfg = manifest["settings"]
    if (
        not manifest["complete"]
        or manifest["signature"] != digest(cfg)
        or len(files) != manifest["count"]
        or len(files) != cfg["sample"]["n"]
    ):
        raise ValueError("Need a completed full generation run")
    rows, sequences, seen = [], [], {}
    exclusions = Counter()
    for p in tqdm(files, desc=root.name, mininterval=15):
        r = read(p)
        q, split = r["question_hash"], r["split"]
        if (
            p.stem != digest(r["id"])
            or split not in ("fit", "test")
            or seen.setdefault(q, split) != split
        ):
            raise ValueError("Invalid filename or split leakage")
        if r["error"] is None or not r["token_scores"]:
            exclusions["ungraded" if r["error"] is None else "no_tokens"] += 1
            continue
        check_record(r)
        x = np.asarray(
            [
                [
                    s["scores"][k]
                    for k in (
                        "angle_boundary",
                        "fisher_normal",
                        "fisher_radial",
                        "nci",
                        "shannon_top20",
                    )
                ]
                for s in r["token_scores"]
            ]
        )
        if not np.isfinite(x).all():
            raise ValueError(f"Nonfinite input {r['id']}")
        a, n, radial, nci, shannon = x.T
        scores = dict(
            length=len(x),
            nci=-nci.mean(),
            radial=radial.mean(),
            shannon_drop=evidence_drop(shannon)[0],
        )
        for k in (16, 64, 128):
            w = windows(x[:, 2:4], k)
            scores[f"radial_w{k}"] = w[:, 0].max()
            scores[f"nci_w{k}"] = -w[:, 1].min()
        blocks = len(x) // 16
        scores["radial_block16"] = (
            radial[: blocks * 16].reshape(-1, 16).mean(1).max() if blocks else radial.mean()
        )
        rows.append(
            dict(
                id=r["id"],
                question_hash=q,
                split=split,
                level=difficulty(r),
                error=int(r["error"]),
                fold=fold_of(q),
                clean=r["parsed_answer"] is not None and r["stop_reason"] != "max_new_tokens",
                **scores,
            )
        )
        sequences.append(x[:, :3].copy())
    return rows, sequences, manifest, dict(exclusions)


def learned(rows, sequences, partitions):
    """Fixed hyperparameters. Scale and learn only on the training questions."""
    y = np.array([r["error"] for r in rows])
    means = np.stack([x.mean(0) for x in sequences])
    mixed = means.copy()
    mixed[:, 2] = [r["radial_w64"] for r in rows]
    pair = np.array([[r["shannon_drop"], r["radial_block16"]] for r in rows])
    pred, audit = {}, []

    def save(name, idx, values):
        target = pred.setdefault(name, np.full(len(y), np.nan))
        if np.isfinite(target[idx]).any():
            raise ValueError("Repeated validation prediction")
        target[idx] = values

    for train, valid in partitions:
        if not len(valid) or len(np.unique(y[train])) < 2:
            raise ValueError("Insufficient training or evaluation support")
        if {rows[i]["question_hash"] for i in train} & {rows[i]["question_hash"] for i in valid}:
            raise ValueError("Overlapping train and held-out questions")
        log = dict(train=len(train), validation=len(valid), errors=int(y[valid].sum()))
        save(
            "shannon_radial16", valid, StandardScaler().fit(pair[train]).transform(pair[valid]).mean(1)
        )
        for name, features in [("mixed64", mixed), ("mean", means)]:
            scale = StandardScaler().fit(features[train])
            z = scale.transform(features)
            clf = LogisticRegression(C=1.0, max_iter=1000).fit(z[train], y[train])
            save(name + "_learned", valid, clf.decision_function(z[valid]))
            log[name] = dict(
                coef=clf.coef_[0].tolist(),
                intercept=float(clf.intercept_[0]),
                mean=scale.mean_.tolist(),
                scale=scale.scale_.tolist(),
            )
            if name == "mixed64":
                save("mixed64_fixed", valid, z[valid] @ [1.0, -1.0, 1.0])
            else:
                # Linear scoring commutes with an average; maximize after scoring.
                values = [
                    scale.transform(sequences[i]) @ clf.coef_[0] + clf.intercept_[0] for i in valid
                ]
                for k in (16, 64, 128):
                    save(f"joint{k}", valid, [windows(x[:, None], k).max() for x in values])
        audit.append(log)
    return pred, audit


def evaluate(source, output, pilot_size=600, seed=42):
    source, output = independent_output(source, output)
    rows, seq, manifest, exclusions = extract(source)
    pilot = stratified([r for r in rows if r["split"] == "fit"], pilot_size, seed)
    pilot_groups = {r["question_hash"] for r in pilot}
    pilot_ids = {r["id"] for r in pilot}
    fit_pilot = np.array([r["id"] in pilot_ids for r in rows])
    in_pilot = np.array([r["question_hash"] in pilot_groups for r in rows])
    old_test = np.array([r["split"] == "test" for r in rows])
    folds = np.array([r["fold"] for r in rows])
    y = np.array([r["error"] for r in rows])
    raw = {
        k: np.asarray([r[k] for r in rows])
        for k in rows[0]
        if k not in ("id", "question_hash", "level", "error", "split", "fold", "clean")
    }
    protocols = dict(
        full_oof=[(folds != k, folds == k) for k in range(5)],
        nonpilot=[(fit_pilot, ~in_pilot)],
        original_test=[(~old_test, old_test)],
    )
    # Match the historical Qwen3-MATH selective experiment, which set aside
    # half the fit questions for threshold calibration, even for ranking.
    if (
        manifest["settings"]["sample"]["task"] == "math"
        and manifest["settings"].get("thinking") is False
    ):
        selective = np.array(
            [
                int(
                    hashlib.sha256(("selective-v1:" + r["question_hash"]).encode()).hexdigest()[:8], 16
                )
                % 2
                == 1
                for r in rows
            ]
        )
        protocols["selective_test"] = [((~old_test) & selective, old_test)]
    summary = dict(
        source=manifest["signature"],
        code=file_hash(__file__),
        seed=seed,
        generated=manifest["count"],
        exclusions=exclusions,
        pilot_size=pilot_size,
        groups=len(set(r["question_hash"] for r in rows)),
        protocols={},
    )
    scores, fold_stats = [], []
    for name, partitions in protocols.items():
        valid = np.logical_or.reduce([v for _, v in partitions])
        pred, audit = learned(
            rows, seq, [(np.flatnonzero(t), np.flatnonzero(v)) for t, v in partitions]
        )
        if not all(np.array_equal(np.isfinite(p), valid) for p in pred.values()):
            raise ValueError("Missing predictions or train leakage")
        stats = {k: metrics(y[valid], s[valid]) for k, s in {**raw, **pred}.items()}
        summary["protocols"][name] = dict(
            n=int(valid.sum()), errors=int(y[valid].sum()), metrics=stats, fits=audit
        )
        if name == "full_oof":
            for f in range(5):
                mask = folds == f
                for k, s in {**raw, **pred}.items():
                    fold_stats.append(dict(fold=f, method=k, **metrics(y[mask], s[mask])))
        for k, v in stats.items():
            scores.append(dict(protocol=name, method=k, **v))
        for i in np.flatnonzero(valid):
            rows[i].update({name + "." + k: s[i] for k, s in pred.items()})
    for i, r in enumerate(rows):
        r["pilot_group"] = int(in_pilot[i])
        r["pilot_row"] = int(fit_pilot[i])
    output.mkdir(parents=True, exist_ok=True)
    table(output / "metrics.csv", scores)
    table(output / "fold_metrics.csv", fold_stats)
    table(output / "questions.csv", rows)
    write(output / "report.json", summary)
    print(source.name, {k: (s["n"], s["errors"]) for k, s in summary["protocols"].items()}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--pilot-size", type=int, default=600)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    evaluate(args.source, args.output, args.pilot_size, args.seed)
