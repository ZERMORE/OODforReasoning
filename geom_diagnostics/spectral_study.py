"""Resumable Top-K Fisher replay and held-out trajectory analysis."""
import argparse
import time
from collections import Counter
from pathlib import Path

import numpy as np

from ood_repro.data import digest
from ood_repro.study_io import check_record, file_hash, independent_output, seal_record
from . import run as g1
from .run import load_source, read, verified_rows, write

BASE = ("fisher_radial", "fisher_normal", "logit_margin", "shannon_top20", "nci")
SPECTRAL = ("sqrt_lambda_max", "effective_rank", "trace", "top_mass", "rank_entropy_control")
PATH = ("alignment", "displacement", "path_fisher")
WIDTHS = (32, 64, 128)


def positive_int(value):
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("must be positive")
    return number


def replay_job(args):
    from argparse import Namespace
    from tqdm import tqdm
    from ood_repro.cli import environment, load_model
    from ood_repro import engine
    from ood_repro.engine import eos_ids, replay
    from .spectral_scorer import SpectralCapture

    source, out = independent_output(args.source, args.output)
    baseline, _ = independent_output(args.baseline, out)
    baseline_manifest = read(baseline/"manifest.json")
    if not baseline_manifest["complete"]:
        raise ValueError(f"Complete the baseline G1 replay first: {baseline}")
    policy, original = load_source(source, args.kind)
    rows_by_id = {r["id"]: r for r in original}
    groups = {split: [] for split in ("fit", "test")}
    for row in verified_rows(baseline, baseline_manifest):
        if row["split"] not in groups or "excluded" in row:
            continue
        original_row = rows_by_id[row["id"]]
        if (row["source_hash"] != original_row["source_hash"]
                or row["error"] != (not original_row["correct"])
                or row["split"] != original_row["split"]):
            raise ValueError(f"G1 and generation sources differ: {row['id']}")
        groups[row["split"]].append(row)
    selected = []
    for group in groups.values():
        group.sort(key=lambda r: digest([42, r["question_hash"], r["id"]]))
        selected.extend(group[:args.limit] if args.limit else group)
    if not selected:
        raise ValueError("No audited fit or test trajectories")
    model_path = Path(args.model or policy["model"]).resolve()
    if model_path.name != Path(policy["model"]).name:
        raise ValueError("Use the original checkpoint snapshot")
    checkpoint = file_hash(model_path/"config.json")
    expected_checkpoint = baseline_manifest["settings"]["checkpoint"]
    if checkpoint != expected_checkpoint:
        raise ValueError("Checkpoint config differs from G1")
    ks = sorted(set(args.k))
    if min(ks) < 2:
        raise ValueError("K must be at least 2")
    code = [Path(__file__), Path(__file__).with_name("spectral_scorer.py"),
            Path(g1.__file__), Path(engine.__file__)]
    settings = dict(source=str(source), baseline=str(baseline),
                    baseline_signature=baseline_manifest["signature"],
                    selection=digest([r["record_hash"] for r in selected]), model=str(model_path),
                    checkpoint=checkpoint, ks=ks, batch_size=args.batch_size, subspace=args.subspace,
                    device=args.device, mode="matched", fisher="conditional_top_k",
                    code={p.name: file_hash(p) for p in code})
    manifest = dict(signature=digest(settings), settings=settings, count=len(selected),
                    splits=dict(Counter(r["split"] for r in selected)), complete=False)
    path = out/"manifest.json"
    saved = read(path) if path.is_file() else None
    if saved and saved["signature"] != manifest["signature"]:
        raise ValueError("Replay settings or inputs changed. Choose a new output directory.")
    if saved and saved["complete"]:
        for _ in verified_rows(out, saved):
            pass
        print(f"Already complete: {out}")
        return
    if not saved and out.exists() and any(out.iterdir()):
        raise ValueError("Nonempty spectral output has no manifest")
    model, tokenizer = load_model(Namespace(model=str(model_path), device=args.device,
                                  dtype=policy["dtype"], attention=policy["attention"],
                                  model_revision=policy["revision"], tokenizer_revision=policy["tokenizer_revision"],
                                  local_files_only=True))
    env = environment(model, tokenizer)
    for prior, fields in ((baseline_manifest.get("environment", {}),
                            ("model_commit","tokenizer_commit","chat_template_hash")),
                          ((saved or {}).get("environment", {}),
                            ("packages","cuda","gpu","implementation_hash"))):
        for key in fields:
            if key in prior and prior[key] != env[key]:
                raise ValueError(f"Replay environment differs for {key}")
    manifest["environment"] = env
    (out/"rows").mkdir(parents=True, exist_ok=True)
    write(path, manifest)
    stops = eos_ids(model, tokenizer) if policy["stop_ids"] is None else set(policy["stop_ids"])
    capture = SpectralCapture(model, ks, args.batch_size, args.subspace)
    for row in tqdm(selected, desc="Spectral replay"):
        dest = out/"rows"/(digest(row["id"])+".json")
        if dest.is_file():
            done = read(dest)
            check_record(done)
            if done["baseline_hash"] != row["record_hash"]:
                raise ValueError(f"Resumed row differs: {row['id']}")
            continue
        item = rows_by_id[row["id"]]
        capture.reset()
        start = time.perf_counter()
        result = replay(model, item["prompt"], item["tokens"], capture, stop_ids=stops,
                        include_eos=policy["include_eos"], save_tokens=True, mode="matched")
        captured = time.perf_counter()
        trace = result["token_scores"]
        old = row["token_scores"]
        if [(v["position"],v["token_id"]) for v in trace] != [(v["position"],v["token_id"]) for v in old]:
            raise ValueError(f"Spectral replay token alignment differs: {row['id']}")
        margins = [v["scores"]["logit_margin"] for v in trace]
        previous = [v["scores"]["logit_margin"] for v in old]
        if not np.isclose(np.mean(margins), np.mean(previous),
                          atol=policy["atol"], rtol=policy["rtol"]):
            raise ValueError(f"Replay margin audit failed: {row['id']}")
        points = capture.finish([v["position"] for v in trace])
        elapsed = time.perf_counter() - captured
        tokens = [dict(position=v["position"], token_id=v["token_id"], step=v.get("step"),
                       scores={**{k:v["scores"][k] for k in BASE}, **p})
                  for v,p in zip(old, points)]
        write(dest, seal_record(dict(id=row["id"], split=row["split"], question_hash=row["question_hash"],
              error=row["error"], baseline_hash=row["record_hash"], token_scores=tokens,
              capture_seconds=captured-start, spectral_seconds=elapsed)))
    finished = list(verified_rows(out, manifest))
    tokens = sum(len(r["token_scores"]) for r in finished)
    capture_time = sum(r["capture_seconds"] for r in finished)
    spectral_time = sum(r["spectral_seconds"] for r in finished)
    write(path, dict(manifest, complete=True, timing=dict(tokens=tokens, replay_capture_seconds=capture_time,
               spectral_seconds=spectral_time, spectral_us_per_token=1e6*spectral_time/tokens)))
    print(f"Complete: {len(finished)} trajectories, {tokens} tokens -> {out}")


def analyze(args):
    from sklearn.metrics import roc_auc_score
    from .ablation import assess
    from .extension_analysis import metrics, table, window

    manifest = read(args.output/"manifest.json")
    if not manifest["complete"]:
        raise ValueError("Complete the spectral replay before analysis")
    ks = manifest["settings"]["ks"]
    features = (*BASE, *(f"k{k}_{name}" for k in ks for name in SPECTRAL))
    path_features = tuple(f"k{k}_{name}" for k in ks for name in PATH)
    rows = []
    for row in verified_rows(args.output, manifest):
        trace = [v["scores"] for v in row["token_scores"]]
        x = {k: np.array([v[k] for v in trace if k in v]) for k in (*features, *path_features)}
        # A path displacement only contributes when the next scored token is adjacent.
        # Evaluate all path features on the same subset of trajectories.
        item = dict(id=row["id"], question_hash=row["question_hash"], label=int(row["error"]),
                    split=row["split"], tokens=len(trace))
        item.update(x)
        rows.append(item)
    known = dict(fisher_radial=1, fisher_normal=1, logit_margin=-1, shannon_top20=-1, nci=-1)
    groups = {"tokens": (features, rows),
              "transitions": (path_features, [r for r in rows if len(r[path_features[0]])])}
    scores, comparisons, predictions, orientation = [], [], [], {}
    for scope,(names, cohort) in groups.items():
        fit = [r for r in cohort if r["split"]=="fit"]
        test = [r for r in cohort if r["split"]=="test"]
        yf, yt = [r["label"] for r in fit], [r["label"] for r in test]
        if len(set(yf))<2 or len(set(yt))<2:
            print(f"Skipping {scope}: need both classes in fit and test")
            continue
        # Choose direction from fit means once; reuse for every window and test set.
        directions = {k: known[k] if k in known else
                      (1 if roc_auc_score(yf, [r[k].mean() for r in fit])>=.5 else -1)
                      for k in names}
        orientation[scope] = directions
        values = {}
        for key, sign in directions.items():
            risk = [sign*r[key] for r in test]
            values[f"{key}/mean"] = [float(x.mean()) for x in risk]
            for w in WIDTHS:
                values[f"{key}/w{w}"] = [window(x, w)[0] for x in risk]
        for key,val in values.items():
            scores.append(dict(scope=scope, method=key, n=len(test), errors=sum(yt), **metrics(yt,val)))
        for i,row in enumerate(test):
            predictions.append(dict(scope=scope, id=row["id"], label=row["label"], tokens=row["tokens"],
                                    **{k:v[i] for k,v in values.items()}))
        pairs = {}
        for key in values:
            feature, view = key.split("/")
            if scope=="tokens" and feature.endswith(("_sqrt_lambda_max","_effective_rank","_trace")):
                controls = ("fisher_radial", "fisher_normal", "shannon_top20",
                            feature.split("_",1)[0]+"_rank_entropy_control")
            elif scope=="transitions" and feature.endswith(("_alignment","_path_fisher")):
                controls = (feature.split("_",1)[0]+"_displacement",)
            else:
                continue
            for control in controls:
                other = f"{control}/{view}"
                pairs[f"{key} vs {other}"] = [(1,key),(-1,other)]
        comparisons.extend(dict(scope=scope, **r) for r in assess(test, values, pairs, args.bootstrap))
    if not scores:
        raise ValueError("No evaluable scores. Use a larger replay limit.")
    out = args.output/"analysis"
    out.mkdir(exist_ok=True)
    table(out/"metrics.csv", scores)
    table(out/"paired.csv", comparisons)
    table(out/"scores.csv", predictions)
    write(out/"protocol.json", dict(source_signature=manifest["signature"], orientations=orientation,
          widths=list(WIDTHS), bootstrap=args.bootstrap, top_mass="full softmax mass before renormalization",
          alignment="squared Euclidean projection onto available leading nonzero eigenvectors",
          path_index="left endpoint; available after the next scored prediction state"))
    print(f"Analysis complete: {out}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="phase", required=True)
    replay_p = sub.add_parser("replay")
    replay_p.add_argument("--kind", choices=("ood","step"), default="ood")
    replay_p.add_argument("--source", type=Path, required=True)
    replay_p.add_argument("--baseline", type=Path, required=True)
    replay_p.add_argument("--output", type=Path, required=True)
    replay_p.add_argument("--model")
    replay_p.add_argument("--device", default="cuda")
    replay_p.add_argument("--k", type=positive_int, nargs="+", default=[20])
    replay_p.add_argument("--subspace", type=positive_int, default=3)
    replay_p.add_argument("--batch-size", type=positive_int, default=32)
    replay_p.add_argument("--limit", type=positive_int, help="Maximum per split, for smoke only")
    analysis = sub.add_parser("analyze")
    analysis.add_argument("--output", type=Path, required=True)
    analysis.add_argument("--bootstrap", type=positive_int, default=1000)
    args = p.parse_args()
    (replay_job if args.phase=="replay" else analyze)(args)


if __name__ == "__main__":
    main()

