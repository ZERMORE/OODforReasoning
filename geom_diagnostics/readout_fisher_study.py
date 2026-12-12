"""Replay Qwen3 MATH or Omni-MATH to compare cross-layer Fisher energy and JS."""
import argparse
from collections import Counter
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from ood_repro.data import digest
from ood_repro.evidence import evidence_drop
from ood_repro.study_io import check_record, file_hash, independent_output, seal_record
from .run import read, verified_rows, write

CHANNELS = ("energy", "js", "entropy_positive_gap", "winner_changed")


def cross_layer(logp, early):
    import math
    import torch

    p, q = logp.exp(), early.exp()
    difference = logp - early
    centered = difference - (p * difference).sum(-1, keepdim=True)
    energy = .5 * (p * centered.square()).sum(-1)
    mixture = torch.logaddexp(logp, early) - math.log(2)
    js = .5 * ((p * (logp - mixture)).sum(-1) + (q * (early - mixture)).sum(-1))
    entropy_gap = (p * logp - q * early).sum(-1).clamp_min(0)
    flip = logp.argmax(-1) != early.argmax(-1)
    return torch.stack((energy, js.clamp(0, math.log(2)), entropy_gap, flip.float()), dim=-1)


def trace(model, row, layers, chunk):
    import torch
    from ood_repro.engine import new_cache
    from .radial_depth import readout_statistics

    prompt, answer, saved = (row[k] for k in ("prompt_token_ids", "generated_token_ids", "token_scores"))
    expected = [(i, token) for i, token in enumerate(answer[:len(saved)])]
    if not prompt or not saved or [(t["position"], t["token_id"]) for t in saved] != expected:
        raise ValueError(f"Saved answer token alignment differs: {row['id']}")
    decoder, head = model.model, model.get_output_embeddings()
    if head.bias is not None:
        raise ValueError("Radial audit requires the bias-free Qwen3 output head")
    device = head.weight.device
    seq = prompt + answer[:len(saved) - 1]
    first = len(prompt) - 1
    states, features, audits = {}, [], []

    def capture(layer):
        def hook(_module, _inputs, output):
            states[layer] = output[0] if isinstance(output, tuple) else output
        return hook

    cache = new_cache()
    with torch.inference_mode(), ExitStack() as handles:
        for layer in layers:
            hook = decoder.layers[layer - 1].register_forward_hook(capture(layer))
            handles.callback(hook.remove)
        for start in range(0, len(seq), chunk):
            end = min(start + chunk, len(seq))
            result = decoder(input_ids=torch.tensor([seq[start:end]], device=device),
                             past_key_values=cache, use_cache=True, return_dict=True)
            cache = result.past_key_values
            if end > first:
                take = slice(max(first - start, 0), None)
                z = result.last_hidden_state[0, take]
                logits = head(z)
                logp = logits.float().log_softmax(-1)
                audit = readout_statistics(logits, z, logits.argmax(-1, keepdim=True))
                audits.append(audit[:, [0, 2]].cpu().numpy())
                stats = []
                for layer in layers:
                    early = head(decoder.norm(states[layer][0, take])).float().log_softmax(-1)
                    stats.append(cross_layer(logp, early))
                features.append(torch.stack(stats, dim=1).cpu().numpy())
            states.clear()
    values, audit = np.concatenate(features), np.concatenate(audits)
    if len(values) != len(saved) or not np.isfinite(values).all() or not np.isfinite(audit).all():
        raise ValueError(f"Invalid or misaligned readout for {row['id']}")
    return values, audit


def difficulty_of(row, task):
    if task == "omni":
        return float(row["difficulty"])
    return int(row["level"].removeprefix("Level "))


def select(args, source, settings):
    questions = args.questions / "questions.json"
    if file_hash(questions) != settings["sample"]["questions_sha256"]:
        raise ValueError("Prepared questions do not match original generation")
    task = settings["sample"]["task"]
    minimum = args.min_difficulty if task == "omni" else args.min_level
    eligible = [q for q in read(questions) if difficulty_of(q, task) >= minimum]
    selected, seen, counts = [], set(), Counter()
    limits = {"fit": args.fit_limit, "test": args.test_limit}
    for q in sorted(eligible, key=lambda q: digest([42, q["question_hash"]])):
        split = q["split"]
        if q["question_hash"] in seen or (limits[split] and counts[split] >= limits[split]):
            continue
        row = read(source / "rows" / (digest(q["id"]) + ".json"))
        if (any(row[k] != q[k] for k in ("id", "split", "question_hash"))
                or difficulty_of(row, task) != difficulty_of(q, task)):
            raise ValueError(f"Source question mismatch: {q['id']}")
        if row["error"] is None or not row["token_scores"]:
            continue
        check_record(row)
        selected.append(dict(id=q["id"], split=split, source_hash=row["record_hash"]))
        seen.add(q["question_hash"])
        counts[split] += 1
    if not all(counts[s] and (not limits[s] or counts[s] == limits[s]) for s in limits):
        raise ValueError(f"Insufficient eligible rows: {counts}")
    return selected


def replay_job(args):
    from tqdm import tqdm
    from ood_repro.cli import environment, load_model
    from . import radial_depth

    source, output = independent_output(args.source, args.output)
    parent = read(source / "manifest.json")
    settings = parent["settings"]
    model_path = (args.model or Path(settings["model"])).resolve()
    config_path = model_path / "config.json"
    config = read(config_path)
    task = settings["sample"]["task"]
    if (not parent["complete"] or task not in {"math", "omni"}
            or config["model_type"] != "qwen3" or file_hash(config_path) != settings["model_config"]):
        raise ValueError("Use completed Qwen3 MATH or Omni-MATH output and its original checkpoint")
    depth = config["num_hidden_layers"]
    layers = [depth - 4, depth - 8]
    selected = select(args, source, settings)
    plan = dict(source=parent["signature"], model=str(model_path), layers=layers, final_layer=depth,
                chunk=args.chunk, task=task, selection=digest(selected),
                difficulty_filter={"min_difficulty": args.min_difficulty} if task == "omni"
                                  else {"min_level": args.min_level},
                channels=list(CHANNELS), implementation=file_hash(__file__),
                radial_reader=file_hash(radial_depth.__file__))
    manifest = dict(settings=plan, count=len(selected), signature=digest(plan), complete=False)
    marker = output / "manifest.json"
    old = read(marker) if marker.exists() else None
    if old and old["signature"] != manifest["signature"]:
        raise ValueError("Replay protocol changed; use a new output directory")
    if old and old["complete"]:
        for _ in verified_rows(output, old):
            pass
        return
    if not old and output.exists() and any(output.iterdir()):
        raise ValueError("Nonempty output without a replay manifest")
    model, tokenizer = load_model(SimpleNamespace(model=str(model_path), dtype=settings["dtype"],
        attention="sdpa", device="cuda", model_revision="main", tokenizer_revision=None,
        local_files_only=True, seed=42))
    env = environment(model, tokenizer)
    for key in ("model_commit", "tokenizer_commit", "chat_template_hash"):
        if env[key] != parent["environment"][key]:
            raise ValueError(f"Original model/tokenizer mismatch: {key}")
    if old and any(old["environment"][k] != env[k] for k in ("packages", "cuda", "gpu")):
        raise ValueError("Resume with the same package versions, CUDA and GPU model")
    manifest["environment"] = env
    (output / "rows").mkdir(parents=True, exist_ok=True)
    write(marker, manifest)
    print(f"Replay layers {layers} vs {depth}; {Counter(r['split'] for r in selected)}", flush=True)
    for entry in tqdm(selected, desc="Readout Fisher replay"):
        name = digest(entry["id"]) + ".json"
        dest = output / "rows" / name
        if dest.exists():
            cached = read(dest)
            check_record(cached)
            if any(cached[k] != entry[k] for k in entry):
                raise ValueError(f"Replay row provenance differs: {name}")
            continue
        row = read(source / "rows" / name)
        if row["record_hash"] != entry["source_hash"]:
            raise ValueError(f"Source row changed: {name}")
        values, audit = trace(model, row, layers, args.chunk)
        saved = [t["scores"] for t in row["token_scores"]]
        reference = np.asarray([s["fisher_radial"] for s in saved])
        scores = trajectory_scores(values, audit, saved)
        write(dest, seal_record(dict(**entry, error=row["error"], difficulty=difficulty_of(row, task),
              clean=row["parsed_answer"] is not None and row["stop_reason"] != "max_new_tokens",
              n_tokens=len(values), winner_logp=float(audit[:, 1].mean()), scores=scores,
              channels=values.tolist(), audit_mae=float(np.abs(reference-audit[:, 0]).mean()),
              radial_reference_mean=float(reference.mean()))))
    for _ in verified_rows(output, manifest):
        pass
    write(marker, dict(manifest, complete=True))


def pool(values):
    width = min(64, len(values))
    sums = np.r_[0., np.cumsum(values, dtype=float)]
    return {"mean": float(values.mean()), "w64": float(((sums[width:] - sums[:-width]) / width).max())}


def trajectory_scores(values, audit, saved):
    scores = {"length": float(len(saved)),
              "shannon_drop": evidence_drop([s["shannon_top20"] for s in saved])[0]}
    traces = {"radial_cached": np.asarray([s["fisher_radial"] for s in saved]),
              "radial_replay": audit[:, 0]}
    for i, name in enumerate(CHANNELS):
        traces[name] = values[:, :, i].mean(axis=1)
        for j, offset in enumerate((4, 8)):
            traces[f"{name}_Lminus{offset}"] = values[:, j, i]
    scores.update({f"{k}/{pooling}": score for k, v in traces.items()
                   for pooling, score in pool(v).items()})
    return scores


def analyze(args):
    from sklearn.metrics import average_precision_score, roc_auc_score

    marker = read(args.output / "manifest.json")
    if not marker["complete"]:
        raise ValueError("Replay is incomplete")
    groups = {"fit": [], "test": []}
    for row in verified_rows(args.output, marker):
        row.pop("channels")
        groups[row["split"]].append(row)
    fit, test = groups["fit"], groups["test"]
    y = np.array([r["error"] for r in test])
    audit = dict(mae=float(np.mean([r["audit_mae"] for r in test])),
                 reference_mean=float(np.mean([r["radial_reference_mean"] for r in test])))
    report = dict(settings=marker["settings"], fit=len(fit), test=len(test),
                  errors=int(y.sum()), audit=audit)
    if not test or not fit or audit["mae"] > .25 * max(audit["reference_mean"], 1e-8):
        raise ValueError(f"Missing split or large final-layer discrepancy: {audit}")
    if args.audit_only:
        write(args.output / "report.json", report)
        print(report, flush=True)
        return
    scores = {k: np.array([r["scores"][k] for r in test]) for k in test[0]["scores"]}
    references = {k: np.sort([r["scores"][k] for r in fit]) for k in scores}

    def rank(k):
        ref = references[k]
        return (np.searchsorted(ref, scores[k], "left") + np.searchsorted(ref, scores[k], "right")) / (2*len(ref))

    base = ["shannon_drop", "radial_cached/w64"]
    probability = base + ["entropy_positive_gap/w64"]
    for name, channels in (("rank_base", base), ("rank_probability", probability),
                           ("rank_probability_energy", probability + ["energy/w64"]),
                           ("rank_probability_js", probability + ["js/w64"]),
                           ("rank_probability_both", probability + ["energy/w64", "js/w64"])):
        scores[name] = np.mean([rank(k) for k in channels], axis=0)
    metrics = {"auroc": roc_auc_score, "ap": average_precision_score}
    contrasts = [("energy/w64", "radial_replay/w64"), ("js/w64", "shannon_drop"),
                 ("energy/w64", "entropy_positive_gap/w64"), ("js/w64", "entropy_positive_gap/w64")]
    contrasts += [(f"rank_probability_{name}", "rank_probability") for name in ("energy", "js", "both")]
    contrasts += [(f"rank_probability_{name}", "rank_base") for name in ("energy", "js", "both")]

    def evaluate(mask):
        labels = y[mask]
        result = dict(n=len(labels), errors=int(labels.sum()))
        if np.unique(labels).size != 2:
            return result
        predictions = {k: v[mask] for k, v in scores.items()}
        estimates = {k: {m: float(f(labels, v)) for m, f in metrics.items()} for k, v in predictions.items()}
        classes = [np.flatnonzero(labels == label) for label in (False, True)]
        rng = np.random.default_rng(42)
        sampled_scores = {k: [] for k in {k for pair in contrasts for k in pair}}
        for _ in range(args.bootstrap):
            ix = np.concatenate([rng.choice(g, len(g), replace=True) for g in classes])
            for k in sampled_scores:
                sampled_scores[k].append([f(labels[ix], predictions[k][ix]) for f in metrics.values()])
        result["metrics"] = estimates
        result["paired"] = {f"{a} vs {b}": {
            m: dict(delta=estimates[a][m]-estimates[b][m], ci95=ci.tolist())
            for m, ci in zip(metrics, np.quantile(np.asarray(sampled_scores[a]) - sampled_scores[b],
                                                  [.025, .975], axis=0).T)
        } for a, b in contrasts}
        return result

    threshold = float(np.quantile([r["winner_logp"] for r in fit], .75))
    clean = np.array([r["clean"] for r in test])
    report.update(high_confidence_threshold=threshold, all=evaluate(np.ones(len(test), dtype=bool)),
                  clean=evaluate(clean),
                  clean_high_confidence=evaluate(clean & np.array([r["winner_logp"] >= threshold for r in test])))
    write(args.output / "report.json", report)
    write(args.output / "predictions.json", [
        dict(id=r["id"], error=r["error"], clean=r["clean"], difficulty=r["difficulty"],
             winner_logp=r["winner_logp"], scores={k: float(v[i]) for k, v in scores.items()})
        for i, r in enumerate(test)])
    print(f"Readout analysis complete: {args.output / 'report.json'}", flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    phases = cli.add_subparsers(dest="phase", required=True)
    replay = phases.add_parser("replay")
    replay.add_argument("--source", type=Path, required=True)
    replay.add_argument("--questions", type=Path, required=True)
    replay.add_argument("--model", type=Path)
    replay.add_argument("--min-difficulty", type=float, default=7.)
    replay.add_argument("--min-level", type=int, choices=range(1, 6), default=4,
                        help="Minimum MATH level, inclusive")
    replay.add_argument("--fit-limit", type=int, default=0)
    replay.add_argument("--test-limit", type=int, default=0)
    replay.add_argument("--chunk", type=int, default=32)
    analysis = phases.add_parser("analyze")
    analysis.add_argument("--bootstrap", type=int, default=1000)
    analysis.add_argument("--audit-only", action="store_true")
    for phase in (replay, analysis):
        phase.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    if args.phase == "replay":
        if args.chunk < 1 or min(args.fit_limit, args.test_limit) < 0:
            cli.error("Use positive chunk size and nonnegative limits (zero means all)")
        replay_job(args)
    else:
        if args.bootstrap < 1:
            cli.error("Bootstrap count must be positive")
        analyze(args)


if __name__ == "__main__":
    main()
