"""P1 diagnostics on verified MATH readouts. No model inference."""
import argparse
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score

from .run import read, verified_rows, write

KEYS = ["js/mean", "js_Lminus4/mean", "js_Lminus8/mean", "js/w64",
        "js_Lminus4/w64", "js_Lminus8/w64", "energy_Lminus4/w64",
        "energy/w64", "winner_changed/mean", "shannon_drop",
        "radial_replay/w64", "radial_replay/mean", "length"]
BASE = ["shannon_drop", "radial_replay/w64"]


def match(rows):
    """Maximize disjoint pairs, then minimize total absolute log-length gap."""
    pairs = []
    for level in range(1, 6):
        for bucket in range(4):
            group = [i for i, r in enumerate(rows)
                     if r["difficulty"] == level and r["bucket"] == bucket]
            bad, good = [[i for i in group if bool(rows[i]["error"]) == label]
                         for label in (True, False)]
            if not bad or not good:
                continue
            x, y = [np.log([rows[i]["n_tokens"] for i in ids]) for ids in (bad, good)]
            cost = np.abs(x[:, None] - y)
            valid = cost <= np.log(1.2) + 1e-12
            a, b = linear_sum_assignment(np.where(valid, cost, len(group)+1))
            pairs.extend((bad[i], good[j]) for i, j in zip(a, b) if valid[i, j])
    return pairs


def auc(x, n):
    # First n observations are errors. Average ranks give tied pairs half credit.
    return (rankdata(x, axis=0)[:n].sum(axis=0)-n*(n+1)/2)/(n*(len(x)-n))


def interval(samples):
    return np.quantile(samples, [.025, .975], axis=0).tolist()


def evaluate(rows, draws):
    rows = sorted(rows, key=lambda r: -int(r["error"]))
    n = sum(int(r["error"]) for r in rows)
    result = dict(n=len(rows), errors=n, sparse=min(n, len(rows)-n) < 20)
    if not 0 < n < len(rows):
        return result
    x = np.array([[r["scores"][k] for k in KEYS] for r in rows])
    labels = np.arange(len(rows)) < n
    point = auc(x, n)
    rng = np.random.default_rng(42)
    cols = [0] + [KEYS.index(k) for k in BASE]
    focus = x[:, cols]
    samples = np.array([auc(focus[np.r_[rng.integers(n, size=n),
                        rng.integers(n, len(rows), size=len(rows)-n)]], n)
                        for _ in range(draws)])
    result["metrics"] = {k: dict(auroc=float(point[j]),
        ap=float(average_precision_score(labels, x[:, j]))) for j, k in enumerate(KEYS)}
    result["js_auc_ci95"] = interval(samples[:, 0])
    result["js_minus"] = {k: dict(delta=float(point[0]-point[cols[j]]),
        ci95=interval(samples[:, 0]-samples[:, j])) for j, k in enumerate(BASE, 1)}
    pairs = match(rows)
    result["matched"] = m = dict(count=len(pairs), error_coverage=len(pairs)/n)
    if pairs:
        a, b = np.array(pairs).T
        win = (x[a] > x[b]).astype(float) + .5*(x[a] == x[b])
        m["pair_accuracy"] = dict(zip(KEYS, win.mean(axis=0).tolist()))
        m["median_lengths_error_correct"] = [float(np.median(x[i, -1])) for i in (a,b)]
        m["pairs_error_correct"] = [[rows[i]["id"], rows[j]["id"]] for i,j in pairs]
        diff = win[:, [0]] - win[:, cols[1:]]
        boot = diff[rng.integers(len(a), size=(draws, len(a)))].mean(axis=1)
        m["js_minus"] = {k: dict(delta=float(diff[:, j].mean()), ci95=interval(boot[:, j]))
                         for j, k in enumerate(BASE)}
    return result


def run(root, pilot, draws):
    marker = read(root/"manifest.json")
    settings = marker["settings"]
    if not marker["complete"] or settings["task"] != "math" or draws < 1:
        raise ValueError("Require completed MATH replay and positive bootstrap count")
    fit, test = [], []
    for r in verified_rows(root, marker):
        r.pop("channels")
        (fit if r["split"] == "fit" else test).append(r)
    cuts = np.quantile([r["winner_logp"] for r in fit], [.25, .5, .75])
    for r in test:
        r["bucket"] = int(np.searchsorted(cuts, r["winner_logp"], side="right"))
    clean = [r for r in test if r["clean"]]
    report = dict(signature=marker["signature"], fit=len(fit), cuts=cuts.tolist(),
                  bootstrap=draws, max_length_ratio=1.2, all_test=evaluate(test, draws))
    cohorts = {"clean": clean}
    if pilot and (pilot/"predictions.json").exists():
        old = read(pilot/"manifest.json")
        ids = {r["id"] for r in read(pilot/"predictions.json")}
        if not old["complete"] or old["settings"]["source"] != settings["source"] or len(ids) != 240:
            raise ValueError("Expected original 240-test MATH pilot from same generation")
        cohorts["clean_without_pilot"] = [r for r in clean if r["id"] not in ids]
        report["pilot_overlap_test"] = sum(r["id"] in ids for r in test)
    else:
        print("No pilot predictions available; skipping pilot exclusion")
    for name, group in cohorts.items():
        report[name] = {}
        for j, key in enumerate(["Q1", "Q2", "Q3", "Q4", "pooled"]):
            subset = group if j == 4 else [r for r in group if r["bucket"] == j]
            rec = evaluate(subset, draws)
            report[name][key] = rec
            print(name, key, rec["n"], "errors", rec["errors"], "pairs",
                  rec.get("matched", {}).get("count", 0), "JS", rec.get("metrics", {}).get(KEYS[0]))
    write(root/"p1_report.json", report)
    print("P1 complete", root/"p1_report.json")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--pilot", type=Path)
    p.add_argument("--bootstrap", type=int, default=2000)
    args = p.parse_args()
    run(args.root, args.pilot, args.bootstrap)
