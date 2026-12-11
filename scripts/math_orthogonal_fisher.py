"""Replay saved MATH answers and score Euclidean-orthogonal radial Fisher."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score
from tqdm import tqdm

from geom_diagnostics.run import read, write
from geom_diagnostics.scorer import fisher_std
from ood_repro.cli import environment, load_model
from ood_repro.data import digest
from ood_repro.engine import eos_ids, replay
from ood_repro.scoring import neutral_point
from ood_repro.study_io import check_record, file_hash, independent_output, seal_record


class OrthogonalScorer:
    def __init__(self, model):
        head = model.get_output_embeddings()
        self.weight = head.weight.detach().float()
        self.center = neutral_point(self.weight, head.bias)

    @torch.no_grad()
    def score(self, z, logits, _token):
        radial = z.float() - self.center
        radial = radial / radial.norm()
        ids = logits.topk(2).indices
        normal = self.weight[ids[0]] - self.weight[ids[1]]
        normal = normal / normal.norm()
        orthogonal = radial - (radial @ normal) * normal
        orthogonal = orthogonal / orthogonal.norm()
        values = fisher_std(self.weight, logits, torch.stack((radial, orthogonal), dim=1))
        return dict(radial=values[0], orthogonal=values[1])


def pool(signal):
    width = min(len(signal), 64)
    prefix = np.r_[0., np.cumsum(signal, dtype=float)]
    return dict(mean=float(np.mean(signal)),
                w64=float(((prefix[width:] - prefix[:-width]) / width).max()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", type=Path, help="Override the checkpoint path recorded in source manifest")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--chunk", type=int, default=64)
    args = parser.parse_args()
    if args.chunk < 1 or (args.limit is not None and args.limit < 1):
        parser.error("Chunk and limit must be positive")
    source, output = independent_output(args.source, args.output)
    source_manifest = read(source / "manifest.json")
    settings = source_manifest["settings"]
    if not source_manifest["complete"] or settings["sample"]["task"] != "math":
        raise ValueError("Use the completed full MATH generation directory")
    checkpoint = (args.model or Path(settings["model"])).resolve()
    if file_hash(checkpoint / "config.json") != settings["model_config"]:
        raise ValueError("Checkpoint configuration differs from source generation")
    source_paths = sorted((source / "rows").glob("*.json"))
    if len(source_paths) != source_manifest["count"]:
        raise ValueError("Source is missing rows")
    plan = dict(source=source_manifest["signature"], model=str(checkpoint),
                chunk=args.chunk, limit=args.limit, code=file_hash(__file__))
    marker = output / "manifest.json"
    old = read(marker) if marker.exists() else None
    if old and old["settings"] != plan:
        raise ValueError("Resume settings differ; use a new output directory")
    if old is None and output.exists() and any(output.iterdir()):
        raise ValueError("Nonempty output directory without an experiment manifest")
    if old and old["complete"]:
        print(f"Already complete: {output / 'report.json'}", flush=True)
        return
    model, tokenizer = load_model(SimpleNamespace(model=str(checkpoint), device="cuda",
        dtype=settings["dtype"], attention="sdpa", model_revision="main",
        tokenizer_revision=None, local_files_only=True, seed=42))
    env = environment(model, tokenizer)
    for key in ("model_commit", "tokenizer_commit", "chat_template_hash"):
        if env[key] != source_manifest["environment"][key]:
            raise ValueError(f"Original checkpoint/tokenizer mismatch: {key}")
    if old and any(old["environment"][key] != env[key] for key in ("packages", "cuda", "gpu")):
        raise ValueError("Resume with the same software and GPU model")
    (output / "rows").mkdir(parents=True, exist_ok=True)
    write(marker, dict(settings=plan, environment=env, complete=False))
    scorer = OrthogonalScorer(model)
    stop = eos_ids(model, tokenizer)
    results = []
    for path in tqdm(source_paths, desc="Scanning source / replaying eligible test rows"):
        row = read(path)
        if row["split"] != "test" or row["error"] is None or not row["token_scores"]:
            continue
        check_record(row)
        dest = output / "rows" / path.name
        if dest.exists():
            result = read(dest)
            check_record(result)
            if result["source_hash"] != row["record_hash"]:
                raise ValueError(f"Resume source row differs: {path.name}")
        else:
            saved = row["token_scores"]
            trace = replay(model, row["prompt_token_ids"], row["generated_token_ids"], scorer,
                           stop_ids=stop, chunk_size=args.chunk, save_tokens=True)["token_scores"]
            identifiers = lambda records: [(t["position"], t["token_id"]) for t in records]
            if identifiers(trace) != identifiers(saved):
                raise ValueError(f"Token alignment differs: {row['id']}")
            orth = [t["scores"]["orthogonal"] for t in trace]
            radial = [t["scores"]["radial"] for t in trace]
            cached = [t["scores"]["fisher_radial"] for t in saved]
            normal = [t["scores"]["fisher_normal"] for t in saved]
            if not np.isfinite(orth).all():
                raise ValueError(f"Undefined orthogonal direction or score: {row['id']}")
            ratio = np.array(cached) / np.maximum(normal, 1e-12)
            result = seal_record(dict(id=row["id"], error=row["error"], source_hash=row["record_hash"],
                radial_replay_mae=float(np.mean(np.abs(np.array(radial) - cached))),
                radial_cached_mean=float(np.mean(cached)),
                scores=dict(orthogonal=pool(orth), radial_replay=pool(radial),
                            radial_cached=pool(cached), ratio=pool(ratio))))
            write(dest, result)
        results.append(result)
        if len(results) == args.limit:
            break
    if not results or (args.limit is not None and len(results) != args.limit):
        raise ValueError("Insufficient eligible test trajectories")
    y = np.array([r["error"] for r in results])
    metrics = {}
    if np.unique(y).size == 2:
        for method in results[0]["scores"]:
            for view in ("mean", "w64"):
                scores = [r["scores"][method][view] for r in results]
                metrics[f"{method}/{view}"] = dict(auroc=float(roc_auc_score(y, scores)),
                                                     ap=float(average_precision_score(y, scores)))
    report = dict(n=len(y), errors=int(y.sum()), metrics=metrics,
        radial_replay_mae=float(np.mean([r["radial_replay_mae"] for r in results])),
        radial_cached_mean=float(np.mean([r["radial_cached_mean"] for r in results])))
    write(output / "report.json", report)
    write(marker, dict(settings=plan, environment=env, complete=True, count=len(y)))
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
