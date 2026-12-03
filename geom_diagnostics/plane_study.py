"""Replay full-vocabulary Fisher planes and evaluate fixed-direction scores."""
import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from ood_repro.data import digest
from ood_repro.study_io import check_record, file_hash, independent_output, seal_record
from . import run as g1
from .run import load_source, read, verified_rows, write

CONTROLS = ("fisher_radial", "fisher_normal", "fisher_direction_max", "fisher_random_plane", "nci", "fdbd_all")
TESTED = "fisher_boundary_plane"
WIDTH = 64


def replay_job(args):
    from argparse import Namespace
    from tqdm import tqdm
    from ood_repro.cli import environment, load_model
    from ood_repro import engine
    from ood_repro.engine import eos_ids, replay
    from .plane_scorer import PlaneScorer

    source, out = independent_output(args.source, args.output)
    baseline, _ = independent_output(args.baseline, out)
    baseline_manifest = read(baseline/"manifest.json")
    if not baseline_manifest["complete"]:
        raise ValueError(f"Complete the baseline G1 replay first: {baseline}")
    policy, original = load_source(source, args.kind)
    rows_by_id = {r["id"]: r for r in original}
    selected = []
    for row in verified_rows(baseline, baseline_manifest):
        if row["split"] != "test" or "excluded" in row:
            continue
        original_row = rows_by_id[row["id"]]
        if (row["source_hash"] != original_row["source_hash"]
                or row["error"] != (not original_row["correct"])
                or row["split"] != original_row["split"]):
            raise ValueError(f"G1 and generation sources differ: {row['id']}")
        row.pop("token_scores")
        selected.append(row)
    selected.sort(key=lambda row: digest([42, row["question_hash"], row["id"]]))
    if args.limit:
        selected = selected[:args.limit]
    if not selected:
        raise ValueError("No audited test trajectories")
    model_path = Path(args.model or policy["model"]).resolve()
    if model_path.name != Path(policy["model"]).name:
        raise ValueError("Use the original checkpoint snapshot")
    checkpoint = file_hash(model_path/"config.json")
    expected_checkpoint = baseline_manifest["settings"]["checkpoint"]
    if checkpoint != expected_checkpoint:
        raise ValueError("Checkpoint config differs from G1")
    code = [Path(__file__), Path(__file__).with_name("plane_scorer.py"),
            Path(g1.__file__), Path(engine.__file__)]
    settings = dict(source=str(source), baseline=str(baseline),
                    baseline_signature=baseline_manifest["signature"],
                    selection=digest([r["record_hash"] for r in selected]), model=str(model_path),
                    checkpoint=checkpoint, device=args.device, mode="matched", fisher="full_vocabulary",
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
        raise ValueError("Nonempty Fisher-plane output has no manifest")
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
    scorer = PlaneScorer(model)
    for row in tqdm(selected, desc="Fisher-plane replay"):
        dest = out/"rows"/(digest(row["id"])+".json")
        if dest.is_file():
            done = read(dest)
            check_record(done)
            if done["baseline_hash"] != row["record_hash"]:
                raise ValueError(f"Resumed row differs: {row['id']}")
            continue
        item = rows_by_id[row["id"]]
        result = replay(model, item["prompt"], item["tokens"], scorer, stop_ids=stops,
                        include_eos=policy["include_eos"], save_tokens=True, mode="matched")
        trace = result["token_scores"]
        baseline_row = read(baseline/"rows"/(digest(row["id"])+".json"))
        check_record(baseline_row)
        if baseline_row["record_hash"] != row["record_hash"]:
            raise ValueError(f"Baseline row changed: {row['id']}")
        old = baseline_row["token_scores"]
        if [(v["position"], v["token_id"]) for v in trace] != [(v["position"], v["token_id"]) for v in old]:
            raise ValueError(f"Fisher-plane replay token alignment differs: {row['id']}")
        margins = [v["scores"]["logit_margin"] for v in trace]
        previous = [v["scores"]["logit_margin"] for v in old]
        if not np.isclose(np.mean(margins), np.mean(previous),
                          atol=policy["atol"], rtol=policy["rtol"]):
            raise ValueError(f"Replay margin audit failed: {row['id']}")
        for key in ("fisher_radial", "fisher_normal"):
            fresh = [v["scores"][key] for v in trace]
            historical = [v["scores"][key] for v in old]
            if not np.isclose(np.mean(fresh), np.mean(historical),
                              atol=policy["atol"], rtol=policy["rtol"]):
                raise ValueError(f"Replay Fisher audit failed for {row['id']}: {key}")
        if any(not np.isfinite(list(token["scores"].values())).all() for token in trace):
            raise ValueError(f"Nonfinite plane scores: {row['id']}")
        for token, original_token in zip(trace, old):
            token["scores"]["nci"] = original_token["scores"]["nci"]
            token["scores"]["fdbd_all"] = original_token["scores"]["fdbd_all"]
        write(dest, seal_record(dict(id=row["id"], split=row["split"], question_hash=row["question_hash"],
              error=row["error"], baseline_hash=row["record_hash"], token_scores=trace)))
    for _ in verified_rows(out, manifest):
        pass
    write(path, dict(manifest, complete=True))
    print(f"Fisher-plane replay complete: {len(selected)} trajectories -> {out}")


def analyze(args):
    from .ablation import assess
    from .extension_analysis import metrics, table
    from ood_repro.aggregation import window_means

    manifest = read(args.output/"manifest.json")
    if not manifest["complete"]:
        raise ValueError("Complete Fisher-plane replay before analysis")
    rows, scores = [], {}
    for row in verified_rows(args.output, manifest):
        rows.append(dict(id=row["id"], question_hash=row["question_hash"], label=int(row["error"])))
        trace = row["token_scores"]
        for key in (*CONTROLS, TESTED):
            direction = -1 if key in ("nci", "fdbd_all") else 1
            risk = direction * np.array([token["scores"][key] for token in trace])
            scores.setdefault(f"{key}/mean", []).append(float(risk.mean()))
            scores.setdefault(f"{key}/w{WIDTH}", []).append(float(window_means(risk, WIDTH).max()))
    labels = [r["label"] for r in rows]
    summary = [dict(method=k, n=len(rows), errors=sum(labels), **metrics(labels, v)) for k, v in scores.items()]
    predictions = [dict(row, **{k: v[i] for k, v in scores.items()}) for i, row in enumerate(rows)]
    comparisons = {}
    for view in ("mean", f"w{WIDTH}"):
        for control in CONTROLS:
            comparisons[f"{TESTED}/{view} vs {control}/{view}"] = [(1, f"{TESTED}/{view}"), (-1, f"{control}/{view}")]
    out = args.output/"analysis"
    out.mkdir(exist_ok=True)
    table(out/"metrics.csv", summary)
    table(out/"scores.csv", predictions)
    paired = assess(rows, scores, comparisons, args.bootstrap)
    table(out/"paired.csv", paired)
    write(out/"protocol.json", dict(source_signature=manifest["signature"], window=WIDTH,
          bootstrap=args.bootstrap, comparisons=len(paired), both_classes=len(set(labels)) == 2,
          orientation="higher Fisher and lower OOD confidence mean higher risk; fixed without labels",
          fitting="none", random_direction_seed=42))
    if len(set(labels)) != 2:
        print("Only one class in this run; ranking metrics are undefined (expected for some smoke runs).")
    print(f"Fisher-plane analysis complete: {out}")


def positive_int(value):
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("must be positive")
    return number


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    phases = parser.add_subparsers(dest="phase", required=True)
    replay = phases.add_parser("replay")
    replay.add_argument("--kind", choices=("ood", "step"), required=True)
    replay.add_argument("--source", type=Path, required=True)
    replay.add_argument("--baseline", type=Path, required=True)
    replay.add_argument("--output", type=Path, required=True)
    replay.add_argument("--model")
    replay.add_argument("--device", default="cuda")
    replay.add_argument("--limit", type=positive_int, help="Test trajectory limit for smoke checks")
    analysis = phases.add_parser("analyze")
    analysis.add_argument("--output", type=Path, required=True)
    analysis.add_argument("--bootstrap", type=positive_int, default=1000)
    args = parser.parse_args()
    (replay_job if args.phase == "replay" else analyze)(args)


if __name__ == "__main__":
    main()
