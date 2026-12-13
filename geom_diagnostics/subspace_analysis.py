"""CPU analysis. Fixed score direction; held-out or out-of-fold diagnostics only."""
import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm

from ood_repro.data import digest
from ood_repro.study_io import check_record, file_hash
from .run import read, write
from .subspace_replay import verify_row


def load(root):
    manifest = read(root / "manifest.json")
    sel = read(root / "selection.json")
    check_record(sel)
    if (
        not manifest["complete"]
        or manifest["settings"]["selection"] != sel["record_hash"]
        or len(sel["rows"]) != manifest["count"]
        or file_hash(root / "basis.npz") != manifest["basis_sha"]
    ):
        raise ValueError("Need a complete, verified replay")
    rows, vectors = [], defaultdict(list)
    for entry in tqdm(sel["rows"], desc="Verifying arrays", mininterval=5):
        rows.append(verify_row(root / "rows", entry))
        with np.load(root / "rows" / (entry["key"] + ".npz")) as arrays:
            for k in arrays.files:
                if k.startswith("probe_"):
                    vectors[k[6:]].append(arrays[k])
    return manifest, sel, rows, {k: np.stack(v) for k, v in vectors.items()}


def table(path, records):
    tmp = path.with_suffix(".csv.tmp")
    fields = list(dict.fromkeys(k for r in records for k in r))
    with tmp.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)
    tmp.replace(path)


def metrics(y, s):
    ok = np.isfinite(s)
    y, s = y[ok], s[ok]
    out = dict(n=len(y), errors=int(y.sum()), auroc=None, ap=None)
    if len(np.unique(y)) == 2:
        out.update(auroc=float(roc_auc_score(y, s)), ap=float(average_precision_score(y, s)))
    return out


def paired(y, x, ref, draws, groups, seed=42):
    """Paired bootstrap. Combine ties before computing weighted ROC and AP."""
    ok = np.isfinite(x) & np.isfinite(ref)
    y, x, ref = y[ok], x[ok], ref[ok]
    if not draws or len(np.unique(y)) < 2:
        return {}
    _, g = np.unique(groups[ok], return_inverse=True)
    ng = g.max() + 1
    rng = np.random.default_rng(seed)

    def ranker(score):
        order = np.argsort(-score, kind="stable")
        ends = np.r_[np.flatnonzero(np.diff(score[order])), len(score) - 1]

        def run(weights):
            w = weights[:, g[order]]
            tp = np.cumsum(w * y[order], axis=1)[:, ends]
            total = np.cumsum(w, axis=1)[:, ends]
            fp = total - tp
            dt = np.diff(tp, axis=1, prepend=0)
            fp_previous = np.pad(fp[:, :-1], ((0, 0), (1, 0)))
            auc = 1 - (dt * (fp + fp_previous)).sum(1) / (2 * tp[:, -1] * fp[:, -1])
            ap = (dt * tp / np.maximum(total, 1)).sum(1) / tp[:, -1]
            return np.column_stack([auc, ap])

        return run

    left, right = ranker(x), ranker(ref)
    estimate = left(np.ones((1, ng))) - right(np.ones((1, ng)))
    delta = []
    for start in range(0, draws, 64):
        size = min(64, draws - start)
        indices = rng.integers(ng, size=(size, ng))
        weights = np.zeros((size, ng), dtype=np.int64)
        np.add.at(weights, (np.arange(size)[:, None], indices), 1)
        counts = weights[:, g] @ y
        weights = weights[(counts > 0) & (counts < weights[:, g].sum(1))]
        if len(weights):
            delta.append(left(weights) - right(weights))
    if not delta:
        return {}
    delta = np.concatenate(delta)
    result = dict(n=len(y), draws=len(delta))
    for j, key in enumerate(["auroc", "ap"]):
        lo, hi = np.percentile(delta[:, j], [2.5, 97.5])
        result[key] = dict(delta=float(estimate[0, j]), low=float(lo), high=float(hi))
    return result


def diagnostics(rows):
    totals, counts = defaultdict(float), defaultdict(int)
    for r in rows:
        for kind, data in r["diagnostics"].items():
            counts[kind] += data["n"]
            for k, v in data.items():
                if k != "n":
                    totals[kind, k] += data["n"] * v
    return [
        dict(kind=kind, n=counts[kind], metric=k, value=s / counts[kind])
        for (kind, k), s in sorted(totals.items())
    ]


def enrich(rows, vectors, eval_start, *, full=False):
    """Probe and simple fusion. Five deterministic question folds on pilot.
    In test mode pilot precedes test, and only pilot can train/calibrate.
    """
    y = np.asarray([r["error"] for r in rows], int)
    groups = np.asarray([r["question_hash"] for r in rows])
    folds = np.array([int(digest(["fs-fold", q])[:8], 16) % 5 for q in groups])
    index = np.arange(len(rows))
    cols = {
        k: np.array([r["scores"].get(k) for r in rows], float)
        for k in sorted(set().union(*(r["scores"] for r in rows)))
    }
    base = ["radial_block16", "shannon_drop", "bottom.angle/w64"]
    alarms = {k: np.full(len(rows), np.nan) for k in base + ["fusion2", "fusion3"]}
    for key in ["fusion2", "fusion3", "high_conf"] + ["probe/" + name for name in vectors]:
        cols[key] = np.full(len(rows), np.nan)
    if full:
        for k in ["learned2", "learned3"]:
            cols[k] = np.full(len(rows), np.nan)
    for fold in [0] if eval_start else range(5):
        test = (index >= eval_start) if eval_start else folds == fold
        cal = (~test) & (folds == (fold + 1) % 5)
        fit = ~(cal | test)
        if not test.any() or not fit.any():
            continue
        training = ~test if full and not eval_start else fit
        if len(np.unique(y[training])) == 2:
            for name, matrix in vectors.items():
                pipe = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=1000))
                pipe.fit(matrix[training], y[training])
                cols["probe/" + name][test] = pipe.predict_proba(matrix[test])[:, 1]
        conf = cols["confidence/mean"]
        cols["high_conf"][test] = conf[test] >= np.quantile(conf[fit], 0.9)
        local = {k: cols[k] for k in base}
        x = np.stack(list(local.values()), axis=1)
        z = (x - np.nanmean(x[fit], 0)) / np.maximum(np.nanstd(x[fit], 0), 1e-10)
        for size in (2, 3):
            k = f"fusion{size}"
            local[k] = z[:, :size].mean(1)
            cols[k][test] = local[k][test]
            if full:
                # Supervised scores only. No in-sample calibration on these predictions.
                valid = np.isfinite(x[:, :size]).all(axis=1)
                tr, te = training & valid, test & valid
                if te.any() and len(np.unique(y[tr])) == 2:
                    pipe = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=1000))
                    pipe.fit(x[tr, :size], y[tr])
                    cols[f"learned{size}"][te] = pipe.predict_proba(x[te, :size])[:, 1]
        for k, score in local.items():
            correct = score[cal & (y == 0) & np.isfinite(score)]
            if len(correct):
                valid = test & np.isfinite(score)
                alarms[k][valid] = score[valid] > np.quantile(correct, 0.9)
    return (
        {k: v[eval_start:] for k, v in cols.items()},
        {k: v[eval_start:] for k, v in alarms.items()},
    )


def operating(y, alarms):
    common = np.isfinite(np.stack(list(alarms.values()))).all(0)
    missed = common & (y == 1) & (alarms["radial_block16"] == 0) & (alarms["shannon_drop"] == 0)
    result = dict(n=int(common.sum()), common_misses=int(missed.sum()), methods={})
    for k, a in alarms.items():
        pos = (a == 1) & common
        tp = int((pos & (y == 1)).sum())
        fp = int((pos & (y == 0)).sum())
        errors = int(y[common].sum())
        correct = int(common.sum()) - errors
        result["methods"][k] = dict(
            tp=tp,
            fp=fp,
            recall=tp / errors if errors else None,
            fpr=fp / correct if correct else None,
            recovered=int((missed & pos).sum()),
        )
    old, new = alarms["fusion2"], alarms["fusion3"]
    for key, label in [("errors", 1), ("correct", 0)]:
        mask = common & (y == label)
        result[key] = dict(
            added=int((mask & (old == 0) & (new == 1)).sum()),
            lost=int((mask & (old == 1) & (new == 0)).sum()),
        )
    return result


def load_full(root):
    """Combine disjoint shards without duplicating token arrays on disk."""
    from .subspace_replay import compatible_settings

    pilot, selection, rows, vectors = load(root / "pilot")
    n_pilot = len(rows)
    parts = ["pilot"] * n_pilot
    profile = selection["settings"]
    if profile["phase"] != "pilot" or profile["split"] != "fit":
        raise ValueError("Expected pilot fit rows")
    selection_ids = {"pilot": selection["record_hash"]}
    seen = {r["id"] for r in rows}
    fit_groups = {r["question_hash"] for r in rows}
    for phase in ("remaining", "test"):
        shard = root / phase
        plan = read(shard / "selection.json")
        check_record(plan)
        cfg = plan["settings"]
        if (
            any(cfg[k] != profile[k] for k in ("parent", "seed", "model_type", "task"))
            or cfg["phase"] != phase
            or cfg["split"] != ("test" if phase == "test" else "fit")
            or len(plan["rows"]) != plan["eligible"]
        ):
            raise ValueError("Inconsistent or incomplete source partition")
        selection_ids[phase] = plan["record_hash"]
        if phase == "remaining":
            if (
                cfg["pilot"] != selection_ids["pilot"]
                or n_pilot + plan["eligible"] != selection["eligible"]
                or plan["eligible_fit"] != selection["eligible"]
            ):
                raise ValueError("Incomplete fit coverage")
            if not plan["rows"]:
                continue
        manifest, _, data, vec = load(shard)
        if (
            manifest["basis_sha"] != pilot["basis_sha"]
            or vec.keys() != vectors.keys()
            or not compatible_settings(
                {**pilot["settings"], "selection": plan["record_hash"]}, manifest["settings"]
            )
            or any(
                pilot["environment"][k] != manifest["environment"][k]
                for k in ("model_commit", "tokenizer_commit", "chat_template_hash", "packages")
            )
        ):
            raise ValueError("Cannot combine incompatible replays or probe bases")
        for row in data:
            if row["id"] in seen or (phase == "test" and row["question_hash"] in fit_groups):
                raise ValueError("Repeated row or fit/test overlap")
            seen.add(row["id"])
            if phase == "remaining":
                fit_groups.add(row["question_hash"])
        rows.extend(data)
        parts.extend([phase] * len(data))
        vectors = {k: np.concatenate((v, vec[k])) for k, v in vectors.items()}
    if len(seen) != len(rows):
        raise ValueError("Duplicate pilot ID")
    merged = dict(
        settings=dict(profile, phase="full", split="all"),
        record_hash=digest(selection_ids),
        tokens=sum(r["audit"]["n"] for r in rows),
        sources=selection_ids,
    )
    return pilot, merged, rows, vectors, np.asarray(parts)


def heldout_report(out, rows, vectors, parts, draws):
    """No tuning on non-pilot questions. Also score the original test subset separately."""
    n = int((parts == "pilot").sum())
    known = {r["question_hash"] for r in rows[:n]}
    keep = np.array([i < n or r["question_hash"] not in known for i, r in enumerate(rows)])
    held = [r for i, r in enumerate(rows) if keep[i]]
    cols, alarms = enrich(held, {k: v[keep] for k, v in vectors.items()}, n, full=True)
    ids = [r["id"] for r in held[n:]]
    groups = np.asarray([r["question_hash"] for r in held[n:]])
    y = np.array([r["error"] for r in held[n:]], int)
    original = parts[keep][n:] == "test"
    results, stats = {}, []
    table(
        out / "heldout_questions.csv",
        [
            dict(
                id=q,
                original_test=bool(original[i]),
                error=int(y[i]),
                **{k: v[i] for k, v in cols.items()},
                **{"alarm_" + k: v[i] for k, v in alarms.items()},
            )
            for i, q in enumerate(ids)
        ],
    )
    for name, mask in [("nonpilot", np.ones(len(y), bool)), ("original_test", original)]:
        results[name] = dict(
            n=int(mask.sum()),
            errors=int(y[mask].sum()),
            operating=operating(y[mask], {k: v[mask] for k, v in alarms.items()}),
            paired=paired(y[mask], cols["fusion3"][mask], cols["fusion2"][mask], draws, groups[mask]),
        )
        for k, x in cols.items():
            if k != "high_conf":
                stats.append(dict(subset=name, method=k, **metrics(y[mask], x[mask])))
    table(out / "heldout_metrics.csv", stats)
    return results, stats


def analyze(root, draws, *, full=False):
    if full:
        manifest, sel, rows, vectors, parts = load_full(root)
    else:
        manifest, sel, rows, vectors = load(root)
    phase = sel["settings"]["phase"]
    y = np.asarray([r["error"] for r in rows], int)
    groups = np.array([r["question_hash"] for r in rows])
    eval_start, combined = 0, rows
    if phase == "test":
        ref, ref_sel, pilot, ref_vec = load(root.parent / "pilot")
        if (
            ref_sel["settings"]["split"] != "fit"
            or ref["basis_sha"] != manifest["basis_sha"]
            or ref_sel["settings"]["parent"] != sel["settings"]["parent"]
            or set(groups).intersection(r["question_hash"] for r in pilot)
        ):
            raise ValueError("Pilot/test overlap or inconsistent provenance")
        combined, eval_start = pilot + rows, len(pilot)
        vectors = {k: np.concatenate((ref_vec[k], v)) for k, v in vectors.items()}
    out = root / "full" / "analysis" if full else root / "analysis"
    out.mkdir(parents=True, exist_ok=True)
    table(out / "deletion.csv", diagnostics(rows))
    summary = dict(
        phase=phase,
        n=len(y),
        errors=int(y.sum()),
        spectrum=manifest["spectrum"],
        selection=sel["record_hash"],
        tokens=sel["tokens"],
        code=file_hash(__file__),
        seconds=sum(r["audit"]["seconds"] for r in rows),
        peak_gib=max(r["audit"]["peak_gib"] for r in rows),
        radial_mae=float(np.mean([r["audit"]["radial_mae"] for r in rows])),
    )
    if phase == "smoke":
        write(out / "report.json", summary)
        print("Smoke only, not a performance estimate:", summary)
        return
    cols, alarms = enrich(combined, vectors, eval_start, full=full)
    summary["operating"] = operating(y, alarms)
    summary["protocol"] = "pilot-trained" if eval_start else "pilot OOF, exploratory"
    if full:
        summary["protocol"] = "all eligible; fixed scores and five-fold group OOF"
        summary["sources"] = sel["sources"]
        summary["heldout"], held_stats = heldout_report(out, rows, vectors, parts, draws)
        folds = np.array([int(digest(["fs-fold", q])[:8], 16) % 5 for q in groups])
        summary["folds"] = [
            dict(fold=f, n=int((folds == f).sum()), errors=int(y[folds == f].sum())) for f in range(5)
        ]
        table(
            out / "fold_metrics.csv",
            [
                dict(fold=f, method=k, **metrics(y[folds == f], x[folds == f]))
                for f in range(5)
                for k, x in cols.items()
                if k != "high_conf"
            ],
        )
    clean = np.array([not r["truncated"] and r["parsed"] for r in rows])
    sizes = cols["length"]
    masks = {
        "all": np.ones_like(clean),
        "parsed_untruncated": clean,
        "lt256": sizes < 256,
        "256_1023": (sizes >= 256) & (sizes < 1024),
        "ge1024": sizes >= 1024,
        "high_conf": cols["high_conf"] == 1,
    }
    levels = np.asarray([r["level"] for r in rows])
    for level in np.unique(levels):
        masks["level=" + level] = levels == level
    if sel["settings"]["task"] == "omni":
        masks["hard_ge7"] = np.array([v != "unknown" and float(v) >= 7 for v in levels])
    results = []
    for subset, mask in masks.items():
        for k, arr in cols.items():
            if k == "high_conf":
                continue
            stats = metrics(y[mask], arr[mask])
            if subset == "all" and stats["n"] > 1:
                ok = np.isfinite(arr)
                a, b = rankdata(sizes[ok]), rankdata(arr[ok])
                if a.std() > 0 and b.std() > 0:
                    stats["rho_length"] = float(np.corrcoef(a, b)[0, 1])
            results.append(dict(subset=subset, method=k, **stats))
    table(out / "metrics.csv", results)
    all_metrics = {r["method"]: r for r in results if r["subset"] == "all"}
    controls = []
    for family in ("random", "svd"):
        for suffix in ("radial/w64", "angle/w64", "path/w64", "tort/w64", "turn/w64", "probe"):
            keys = [
                f"probe/{family}{i}" if suffix == "probe" else f"{family}{i}.{suffix}"
                for i in range(manifest["settings"]["seeds"])
            ]
            target = "probe/bottom" if suffix == "probe" else "bottom." + suffix
            for metric in ("auroc", "ap"):
                stats = [all_metrics[k][metric] for k in keys if all_metrics[k][metric] is not None]
                if stats:
                    controls.append(
                        dict(
                            family=family,
                            method=suffix,
                            metric=metric,
                            seeds=len(stats),
                            mean=float(np.mean(stats)),
                            std=float(np.std(stats)),
                            bottom=all_metrics[target][metric],
                        )
                    )
    table(out / "controls.csv", controls)
    table(
        out / "questions.csv",
        [
            dict(
                id=r["id"],
                level=r["level"],
                **(
                    {"origin": parts[i], "fold": int(folds[i]), "question_hash": groups[i]}
                    if full
                    else {}
                ),
                error=r["error"],
                parsed=r["parsed"],
                truncated=r["truncated"],
                **{k: v[i] for k, v in cols.items()},
                **{"alarm_" + k: v[i] for k, v in alarms.items()},
            )
            for i, r in enumerate(rows)
        ],
    )
    comparisons = [
        ("orthogonal/w64", "radial/w64"),
        ("bottom.radial/w64", "radial/w64"),
        ("remove_top5/w64", "radial/w64"),
        ("bottom.path/w64", "full.path/w64"),
        ("bottom.angle/w64", "full.angle/w64"),
        ("bottom.tort/w64", "full.tort/w64"),
        ("bottom.tort/seg_mean", "bottom.tort/shuffled_seg_mean"),
        ("motion_conf/w64", "motion_shift/w64"),
        ("fusion3", "fusion2"),
    ]
    if full:
        comparisons.append(("learned3", "learned2"))
    summary["paired"] = {
        f"{a} - {b}": paired(y, cols[a], cols[b], draws, groups)
        for a, b in tqdm(comparisons, desc="Paired bootstrap")
    }
    summary["primary"] = {
        k: all_metrics[k]
        for k in [
            "length",
            "shannon_drop",
            "radial/w64",
            "bottom.radial/w64",
            "bottom.path/w64",
            "bottom.angle/w64",
            "bottom.tort/w64",
            "fusion2",
            "fusion3",
            "probe/bottom",
        ]
    }
    if full:
        for key in ("learned2", "learned3"):
            summary["primary"][key] = all_metrics[key]
    write(out / "report.json", summary)

    def fmt(value):
        return f"{100*value:.2f}" if value is not None else "—"

    lines = [
        f"# FisherSubspace · {phase}",
        "",
        f"{summary['protocol']} · n={len(y)}, errors={y.sum()}",
        "",
        "| Method | n | AUROC ×100 | AP ×100 |",
        "|---|---:|---:|---:|",
    ]
    for name, r in summary["primary"].items():
        lines.append(f"| {name} | {r['n']} | {fmt(r['auroc'])} | {fmt(r['ap'])} |")
    lines += ["", "| Paired contrast | ΔAUROC [95% CI] | ΔAP [95% CI] |", "|---|---:|---:|"]
    for name, result in summary["paired"].items():
        if result:
            cells = [
                f"{fmt(s['delta'])} [{fmt(s['low'])}, {fmt(s['high'])}]"
                for s in (result["auroc"], result["ap"])
            ]
            lines.append(f"| {name} | {cells[0]} | {cells[1]} |")
    if full:
        lines += [
            "",
            "Pilot-trained diagnostics only on held-out questions. AUROC / AP ×100",
            "",
            "| Method | Excluding pilot | Original test |",
            "|---|---:|---:|",
        ]
        by_key = {(r["method"], r["subset"]): r for r in held_stats}
        for k in summary["primary"]:
            cells = []
            for group in ("nonpilot", "original_test"):
                r = by_key[k, group]
                cells.append(f"{fmt(r['auroc'])} / {fmt(r['ap'])} (n={r['n']})")
            lines.append(f"| {k} | {cells[0]} | {cells[1]} |")
    op = summary["operating"]
    lines += [
        "",
        f"Common calibration coverage n={op['n']}, missed by both single methods={op['common_misses']}",
        "",
        "| Method | Recall % | FPR % | Recovered |",
        "|---|---:|---:|",
    ]
    for k, result in op["methods"].items():
        lines.append(
            f"| {k} | {fmt(result['recall'])} | {fmt(result['fpr'])} | {result['recovered']} |"
        )
    (out / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    for name, r in summary["primary"].items():
        print(name, "n=", r["n"], "AUROC=", r["auroc"], "AP=", r["ap"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true", help="Combine pilot, remaining fit and test")
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--bootstrap", type=int, default=2000)
    args = parser.parse_args()
    if args.bootstrap < 0:
        parser.error("Invalid bootstrap count")
    analyze(args.root, args.bootstrap, full=args.full)
