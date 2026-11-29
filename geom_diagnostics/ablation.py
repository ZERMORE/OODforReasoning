"""Offline feature and sequence-aggregation ablations on saved G1 traces."""
import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import genpareto
from sklearn.metrics import roc_auc_score

from ood_repro.evidence import evidence_drop
from ood_repro.study_io import check_record
from .extension_analysis import metrics, table, window
from .run import read, write

PROB = ("mean_logprob", "logit_margin", "shannon_top20")
GEOM = ("angle_boundary", "fisher_normal", "fisher_radial", "fisher_random", "norm", "varentropy_sqrt")
SIGNALS = ("fisher_radial", "fisher_normal", "nci", "fdbd_all", "shannon_top20")
VIEWS = ("mean", "w16", "w32", "w64", "w128", "evidence_drop", "raw_peak",
         "cluster_peak", "cluster_rate", "cluster_area", "evt")


def records(path, partial=False):
    manifest = read(path/"manifest.json")
    files = sorted((path/"rows").glob("*.json"))
    if not partial and (not manifest["complete"] or len(files) != manifest["count"]):
        raise ValueError(f"Incomplete replay: {path}")
    for file in files:
        row = read(file)
        check_record(row)
        if "excluded" not in row:
            yield row


def signals(row):
    trace = row["token_scores"]
    keys = set(PROB+GEOM+SIGNALS)-{"varentropy_sqrt"}
    values = {k: np.array([s["scores"][k] for s in trace], dtype=float) for k in keys}
    values["varentropy_sqrt"] = values["norm"]*values["fisher_radial"]
    return values


def peaks(values, threshold, gap):
    hits = np.flatnonzero(values > threshold)
    if not len(hits):
        return np.array([], dtype=float)
    groups = np.split(hits, np.flatnonzero(np.diff(hits) > gap)+1)
    return np.asarray([np.max(values[g])-threshold for g in groups])


def fit_tail(values, q, gap):
    threshold = float(np.quantile(np.concatenate(values), q))
    maxima = np.concatenate([peaks(v, threshold, gap) for v in values])
    duration = sum(map(len, values))
    if len(maxima) < 50 or np.ptp(maxima) == 0:
        return {"threshold": threshold, "gap": gap, "count": len(maxima), "gpd": None}
    shape, _, scale = genpareto.fit(maxima, floc=0)
    gpd = [float(shape), float(scale)] if np.isfinite(shape+scale) and scale > 0 else None
    return dict(threshold=threshold, gap=gap, count=len(maxima), gpd=gpd, rate=len(maxima)/duration)


def pool(values, tail):
    out = {"mean": float(values.mean()), "evidence_drop": evidence_drop(-values)[0],
           "raw_peak": float(values.max())}
    out.update({f"w{w}": window(values,w)[0] for w in (16,32,64,128)})
    maximums = peaks(values,tail["threshold"],tail["gap"])
    out["cluster_peak"] = float(maximums.max()) if len(maximums) else 0.
    out["cluster_rate"] = 100*len(maximums)/len(values)
    out["cluster_area"] = float(np.maximum(values-tail["threshold"],0).mean())
    if not tail["gpd"]:
        out["evt"] = None
    elif not len(maximums):
        out["evt"] = 0.
    else:
        shape, scale = tail["gpd"]
        expected = tail["rate"]*len(values)*genpareto.sf(out["cluster_peak"],shape,scale=scale)
        out["evt"] = float(-np.log(max(-np.expm1(-expected),1e-15)))
    return out


def feature_sets():
    result = {"prob": PROB, **{f"prob+{k}": PROB+(k,) for k in GEOM}}
    result.update({"prob+angle+normal": PROB+GEOM[:2],
                   "prob+norm+varentropy": PROB+GEOM[-2:]})
    return result


def fit_models(x,y):
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import LogisticRegression
    models = {}
    for name, keys in feature_sets().items():
        model = make_pipeline(StandardScaler(),LogisticRegression(C=1.,max_iter=500))
        model.fit([[r[k] for k in keys] for r in x],y)
        models[name] = model
    return models


def assess(rows, scores, comparisons, draws):
    labels = np.asarray([r["label"] for r in rows])
    blocks = defaultdict(list)
    for i,r in enumerate(rows):
        blocks[r["question_hash"]].append(i)
    blocks = list(blocks.values())
    rng = np.random.default_rng(42)
    if len(np.unique(labels)) != 2:
        return []
    targets = {k: np.asarray(values,dtype=float) for k,values in scores.items() if all(v is not None for v in values)}
    active = {k: terms for k,terms in comparisons.items() if all(s in targets for _,s in terms)}
    keys = {s for terms in active.values() for _,s in terms}

    rankings = {}
    for k in keys:
        order = np.argsort(-targets[k], kind="stable")
        cuts = np.r_[0,np.flatnonzero(np.diff(targets[k][order]))+1]
        rankings[k] = (order, cuts)

    def effect(weights):
        by_class = weights*labels
        readings = {}
        for k,(order,cuts) in rankings.items():
            weight = np.add.reduceat(weights[order],cuts)
            positive = np.add.reduceat(by_class[order],cuts)
            included = weight>0
            tp = np.cumsum(positive[included],dtype=float)
            fp = np.cumsum((weight-positive)[included],dtype=float)
            recall = np.r_[0.,tp/tp[-1]]
            fpr = np.r_[0.,fp/fp[-1]]
            precision = np.r_[1.,tp/(tp+fp)]
            recall_delta = np.diff(recall)
            readings[k] = np.array([np.dot(np.diff(fpr),(recall[1:]+recall[:-1])*.5),
                                    np.dot(recall_delta,precision[1:]),
                                    np.dot(recall_delta,(precision[1:]+precision[:-1])*.5)])
        return [sum(coef*readings[k] for coef,k in terms) for terms in active.values()]

    if not active:
        return []
    estimated = effect(np.ones(len(rows),dtype=int))
    samples = []
    for _ in range(draws):
        sample = np.concatenate([blocks[i] for i in rng.integers(len(blocks),size=len(blocks))])
        weights = np.bincount(sample,minlength=len(rows))
        positives = weights @ labels
        if 0 < positives < len(sample):
            samples.append(effect(weights))
    lows, highs = np.quantile(samples,[.025,.975],axis=0) if samples else (
        np.full((len(active),3),np.nan),np.full((len(active),3),np.nan))
    return [dict(comparison=name,metric=m,delta=float(estimated[i][j]),draws=len(samples),
                 ci_low=float(lows[i,j]) if samples else None,ci_high=float(highs[i,j]) if samples else None)
            for i,name in enumerate(active) for j,m in enumerate(("auroc","ap","pr_auc"))]


def run(args):
    fit, y, null = [], [], defaultdict(list)
    print("Reading source fit/calibration traces",flush=True)
    for domain in ("gsm8k","math"):
        for row in records(args.g1/domain):
            if row["split"] == "fit":
                fit.append({k:float(v.mean()) for k,v in signals(row).items()})
                y.append(int(row["error"]))
            elif row["split"] == "calibration" and not row["error"]:
                for k,v in signals(row).items():
                    if k in SIGNALS:
                        null[k].append(v)
    policy = read(args.extension/"frozen-policy.json")
    signs = policy["signs"]
    orientation = {k: 1 if roc_auc_score(y,[r[k] for r in fit]) >= .5 else -1 for k in GEOM}
    tails = {k:fit_tail([-signs[k]*s for s in null[k]],args.quantile,args.gap) for k in SIGNALS}
    models = fit_models(fit,y)
    args.output.mkdir(parents=True,exist_ok=True)
    write(args.output/"protocol.json",dict(signs=signs,orientation=orientation,tails=tails,
          quantile=args.quantile,gap=args.gap,bootstrap=args.bootstrap,source_fit=len(fit)))
    for task in args.tasks:
        print(f"Analyzing {task}",flush=True)
        source = (args.g1/task if task in ("gsm8k","math","step") else args.extension/task/"scored")
        dataset = read(source/"manifest.json")
        provisional = not dataset["complete"] or len(list((source/"rows").glob("*.json"))) != dataset["count"]
        rows, features, aggregation = [], [], []
        for row in records(source, partial=task=="processbench"):
            if task in ("gsm8k","math","step","processbench") and row["split"] != "test":
                continue
            values = signals(row)
            features.append({k:float(v.mean()) for k,v in values.items()})
            aggregation.append({f"{k}/{view}": value for k in SIGNALS
                                for view,value in pool(-signs[k]*values[k],tails[k]).items()})
            parsed = row.get("answer") is not None and row.get("stop_reason") != "max_new_tokens"
            rows.append(dict(id=row["id"],question_hash=row["question_hash"],length=len(values[SIGNALS[0]]),
                             valid=parsed,label=int(row["first_error"]>=0 if task=="processbench" else row["error"])))
        if not rows:
            raise ValueError(f"No test rows: {task}")
        dest = args.output/task
        dest.mkdir(exist_ok=True)
        tests = {k:list(model.decision_function([[r[s] for s in feature_sets()[k]] for r in features]))
                 for k,model in models.items()}
        tests.update({k:[factor*r[k] for r in features] for k,factor in orientation.items()})
        tests["length_only"] = [r["length"] for r in rows]
        agg = {k:[r[k] for r in aggregation] for k in aggregation[0]}
        groups = {"all":list(range(len(rows)))}
        for bot,top in ((0,64),(64,128),(128,256),(256,float("inf"))):
            groups[f"{bot+1}-{top}"] = [i for i,r in enumerate(rows) if bot<r["length"]<=top]
        if task == "supergpqa":
            groups["parsed_nontruncated"] = [i for i,r in enumerate(rows) if r["valid"]]
        for file,scores in (("feature_ablation",tests),("aggregation_ablation",agg)):
            table(dest/f"{file}.csv",[dict(group=group,method=k,n=len(ix),errors=sum(target),
                  **metrics(target,[vals[i] for i in ix])) for group,ix in groups.items() if ix
                  for target in [[rows[i]["label"] for i in ix]]
                  for k,vals in scores.items() if all(vals[i] is not None for i in ix)])
        feature_comps = {k:[(1,k),(-1,"prob")] for k in tests if k.startswith("prob+")}
        ag_comps = {f"radial/{view}-mean":[(1,f"fisher_radial/{view}"),(-1,"fisher_radial/mean")]
                    for view in VIEWS if view!="mean"}
        ag_comps.update({f"window_gain_vs_{k}":[(1,"fisher_radial/w64"),(-1,"fisher_radial/mean"),
                        (-1,f"{k}/w64"),(1,f"{k}/mean")] for k in SIGNALS[1:]})
        table(dest/"paired.csv",assess(rows,tests,feature_comps,args.bootstrap)+assess(rows,agg,ag_comps,args.bootstrap))
        write(dest/"summary.json",dict(n=len(rows),errors=sum(r["label"] for r in rows),provisional=provisional,
              groups={k:len(v) for k,v in groups.items()},fallback={str(w):sum(r["length"]<=w for r in rows)
                           for w in (16,32,64,128)}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("g1","extension","output"):
        parser.add_argument("--"+name,type=Path,required=True)
    parser.add_argument("--tasks",nargs="+",choices=("gsm8k","math","step","csqa","aqua","supergpqa","processbench"),
                        default=("gsm8k","math","step","csqa","aqua","supergpqa","processbench"))
    parser.add_argument("--bootstrap",type=int,default=1000)
    parser.add_argument("--quantile",type=float,default=.95)
    parser.add_argument("--gap",type=int,default=4)
    args = parser.parse_args()
    if not 0<args.quantile<1 or args.gap<1 or args.bootstrap<0:
        parser.error("Require quantile in (0,1), gap >= 1 and bootstrap >= 0")
    run(args)


if __name__ == "__main__":
    main()
