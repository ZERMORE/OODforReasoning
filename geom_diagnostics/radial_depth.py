"""Replay Qwen2.5 MATH trajectories and test depth-wise radial Fisher."""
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


CHANNELS = ("radial", "entropy", "winner_logp", "norm", "varentropy")


def select(args, source, manifest):
    questions = args.questions / "questions.json"
    if file_hash(questions) != manifest["settings"]["sample"]["questions_sha256"]:
        raise ValueError("Prepared questions do not match the source experiment")
    seen, chosen = set(), []
    for split, count in (("fit", args.fit), ("test", args.test)):
        candidates = (q for q in read(questions) if q["split"] == split)
        selected = []
        for question in sorted(candidates, key=lambda q: digest([args.seed, q["question_hash"]])):
            key = question["question_hash"]
            if key in seen:
                continue
            path = source / "rows" / (digest(question["id"]) + ".json")
            row = read(path)
            if (row["id"], row["split"], row["question_hash"]) != (question["id"], split, key):
                raise ValueError(f"Source row identity mismatch: {path}")
            if row["error"] is None or not row["token_scores"]:
                continue
            check_record(row)
            seen.add(key)
            selected.append({"id": row["id"], "split": split, "source_hash": row["record_hash"]})
            if len(selected) == count:
                break
        if len(selected) != count:
            raise ValueError(f"Only {len(selected)} eligible {split} trajectories")
        chosen.extend(selected)
    return chosen


def readout_statistics(logits, states, winner):
    # Qwen2.5 uses a bias-free head and zero neutral point. In exact arithmetic
    # Var_p(W z / ||z||) equals Var_p(log p) / ||z||^2.
    import torch

    logp = logits.float().log_softmax(dim=-1)
    p = logp.exp()
    mean = (p * logp).sum(dim=-1)
    variance = (p * (logp - mean[:, None]).square()).sum(dim=-1)
    norm = states.float().norm(dim=-1)
    return torch.stack((variance.sqrt() / norm, -mean,
                        logp.gather(1, winner).squeeze(1), norm, variance), dim=-1)


def trace_depth(model, row, layers, chunk_size):
    import torch
    from ood_repro.engine import new_cache

    decoder = model.model
    head = model.get_output_embeddings()
    if head.bias is not None:
        raise ValueError("This replay uses the bias-free radial Fisher identity")
    prompt, generated = row["prompt_token_ids"], row["generated_token_ids"]
    cached = row["token_scores"]
    positions = [token["position"] for token in cached]
    if (not prompt or not generated or positions != list(range(len(positions)))
            or [token["token_id"] for token in cached] != generated[:len(positions)]):
        raise ValueError(f"Unexpected saved token alignment: {row['id']}")
    states, chunks = {}, []

    def capture(layer):
        def hook(_module, _inputs, output):
            states[layer] = output[0] if isinstance(output, tuple) else output
        return hook

    device = head.weight.device
    cache = new_cache()
    with torch.inference_mode(), ExitStack() as hooks:
        for layer in layers[:-1]:
            handle = decoder.layers[layer - 1].register_forward_hook(capture(layer))
            hooks.callback(handle.remove)
        # The state at the last prompt token predicts the first answer token.
        for start in range(0, len(prompt) - 1, chunk_size):
            ids = prompt[start:min(start + chunk_size, len(prompt) - 1)]
            result = decoder(input_ids=torch.tensor([ids], device=device),
                             past_key_values=cache, use_cache=True, return_dict=True)
            cache = result.past_key_values
            states.clear()
        inputs = ([prompt[-1]] + generated[:-1])[:len(positions)]
        for start in range(0, len(inputs), chunk_size):
            ids = inputs[start:start + chunk_size]
            result = decoder(input_ids=torch.tensor([ids], device=device),
                             past_key_values=cache, use_cache=True, return_dict=True)
            cache = result.past_key_values
            final = result.last_hidden_state[0]
            final_logits = head(result.last_hidden_state)[0]
            winner = final_logits.argmax(dim=-1, keepdim=True)
            stats = []
            for layer in layers[:-1]:
                z = decoder.norm(states[layer])
                stats.append(readout_statistics(head(z)[0], z[0], winner))
            stats.append(readout_statistics(final_logits, final, winner))
            chunks.append(torch.stack(stats, dim=1).cpu().numpy())
            states.clear()
    values = np.concatenate(chunks)
    if not np.isfinite(values).all():
        raise ValueError(f"Nonfinite depth features: {row['id']}")
    return values


def replay(args):
    from ood_repro.cli import environment, load_model
    from tqdm import tqdm

    source, output = independent_output(args.source, args.output)
    parent = read(source / "manifest.json")
    settings = parent["settings"]
    checkpoint = args.model.resolve()
    config = read(checkpoint / "config.json")
    if (not parent["complete"] or settings["sample"]["task"] != "math"
            or settings["dtype"] != "bfloat16" or config["model_type"] != "qwen2"
            or "Qwen2.5-7B-Instruct" not in settings["model"]
            or file_hash(checkpoint / "config.json") != settings["model_config"]):
        raise ValueError("Use the completed Qwen2.5-7B-Instruct MATH run and its original checkpoint")
    depth = config["num_hidden_layers"]
    layers = sorted({round(depth * .50), round(depth * .75), *range(depth - 3, depth + 1)})
    selected = select(args, source, parent)
    plan = dict(source=parent["signature"], checkpoint=str(checkpoint), layers=layers,
                channels=list(CHANNELS), selected=selected, chunk=args.chunk, seed=args.seed,
                code=file_hash(__file__))
    signature = digest(plan)
    marker = output / "manifest.json"
    old = read(marker) if marker.exists() else None
    if old and (old["settings"] != plan or old["signature"] != signature):
        raise ValueError("Replay settings changed; choose a new output directory")
    if old and old["complete"]:
        for _ in verified_rows(output, old):
            pass
        print(f"Replay already complete: {output}", flush=True)
        return
    model, tokenizer = load_model(SimpleNamespace(model=str(checkpoint), dtype="bfloat16",
        attention="sdpa", device="cuda", model_revision="main", tokenizer_revision=None,
        local_files_only=True, seed=args.seed))
    env = environment(model, tokenizer)
    for key in ("model_commit", "tokenizer_commit", "chat_template_hash"):
        if env[key] != parent["environment"][key]:
            raise ValueError(f"Original model/tokenizer mismatch: {key}")
    if old and any(old["environment"][key] != env[key] for key in ("packages", "cuda", "gpu")):
        raise ValueError("Resume replay with the same package versions, CUDA and GPU model")
    manifest = dict(settings=plan, signature=signature, count=len(selected),
                    complete=False, environment=env)
    (output / "rows").mkdir(parents=True, exist_ok=True)
    write(marker, manifest)
    print(f"Replay {len(selected)} questions, layers {layers}", flush=True)
    for entry in tqdm(selected, desc="Radial Fisher replay"):
        name = digest(entry["id"]) + ".json"
        path = output / "rows" / name
        if path.exists():
            cached = read(path)
            check_record(cached)
            if cached["source_hash"] != entry["source_hash"]:
                raise ValueError(f"Replay row provenance mismatch: {path}")
            continue
        row = read(source / "rows" / name)
        check_record(row)
        if row["record_hash"] != entry["source_hash"]:
            raise ValueError(f"Source changed: {name}")
        values = trace_depth(model, row, layers, args.chunk)
        reference = np.array([t["scores"]["fisher_radial"] for t in row["token_scores"]])
        difference = np.abs(reference - values[:, -1, 0])
        audit = dict(mean_abs=float(difference.mean()), p95_abs=float(np.quantile(difference, .95)),
                     reference_mean_abs=float(np.abs(reference).mean()))
        shannon = evidence_drop([t["scores"]["shannon_top20"] for t in row["token_scores"]])[0]
        write(path, seal_record(dict(**entry, error=row["error"],
              clean=row["parsed_answer"] is not None and row["stop_reason"] != "max_new_tokens",
              values=values.tolist(), audit=audit, shannon_drop=shannon)))
    for _ in verified_rows(output, manifest):
        pass
    write(marker, dict(manifest, complete=True))
    print(f"Replay complete: {output}", flush=True)


def pool(signal):
    width = min(len(signal), 64)
    sums = np.r_[0., np.cumsum(signal, dtype=float)]
    windows = (sums[width:] - sums[:-width]) / width
    return [signal.mean(), windows.min(), windows.max()]


def shape(curves):
    diffs = np.diff(curves[:, -4:], axis=1)
    return np.column_stack((curves[:, -1] - curves[:, -4],
                            np.maximum(0., -diffs.min(axis=1)),
                            np.abs(diffs).sum(axis=1),
                            curves.argmax(axis=1) / (curves.shape[1] - 1)))


def features(values, center, scale, seed):
    scaled = (values - center) / scale
    radial = scaled[:, :, 0]
    rng = np.random.default_rng(seed)
    order = rng.random(radial[:, :-1].shape).argsort(axis=1)
    shuffled = np.column_stack((np.take_along_axis(radial[:, :-1], order, axis=1), radial[:, -1]))

    def summarize(columns):
        return np.concatenate([pool(col) for col in columns.T])

    baseline = pool(values[:, -1, 0])
    probability = summarize(np.column_stack((shape(scaled[:, :, 1]), shape(scaled[:, :, 2]),
                                          scaled[:, -1, 1:3])))
    radial_shape = summarize(shape(radial))
    unordered = summarize(np.column_stack((radial[:, :-1].mean(axis=1), radial[:, :-1].std(axis=1),
                                         radial[:, :-1].min(axis=1), radial[:, :-1].max(axis=1))))
    components = summarize(np.column_stack((shape(scaled[:, :, 3]), shape(scaled[:, :, 4]),
                                          scaled[:, -1, 3:5])))
    return {
        "length_only": [np.log(len(values))],
        "final_radial": baseline,
        "final_plus_probability": np.r_[baseline, probability],
        "final_plus_radial_depth": np.r_[baseline, radial_shape],
        "final_plus_both": np.r_[baseline, probability, radial_shape],
        "final_plus_unordered_radial": np.r_[baseline, unordered],
        "final_plus_shuffled_radial": np.r_[baseline, summarize(shape(shuffled))],
        "final_plus_norm_varentropy": np.r_[baseline, components],
    }


def compare(labels, scores, reference, draws, seed):
    from sklearn.metrics import average_precision_score, roc_auc_score

    rng = np.random.default_rng(seed)
    groups = [np.flatnonzero(labels == label) for label in (False, True)]
    measures = {"auroc": roc_auc_score, "ap": average_precision_score}
    result = {name: {} for name in scores}
    for metric, measure in measures.items():
        baseline = scores[reference]
        for name, prediction in scores.items():
            value = float(measure(labels, prediction))
            result[name][metric] = value
        differences = {name: [] for name in scores if name != reference}
        for _ in range(draws):
            index = np.concatenate([rng.choice(group, size=len(group), replace=True) for group in groups])
            base = measure(labels[index], baseline[index])
            for name in differences:
                differences[name].append(measure(labels[index], scores[name][index]) - base)
        for name, values in differences.items():
            result[name][metric + "_delta_95ci"] = np.quantile(values, [.025, .975]).tolist()
    return result


def analyze(args):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    marker = read(args.output / "manifest.json")
    if not marker["complete"]:
        raise ValueError("Finish replay before analysis")
    rows = list(verified_rows(args.output, marker))
    fit, test = ([r for r in rows if r["split"] == split] for split in ("fit", "test"))
    counts = {split: dict(Counter("error" if r["error"] else "correct" for r in group))
              for split, group in (("fit", fit), ("test", test))}
    audit = {stat: float(np.mean([r["audit"][stat] for r in rows]))
             for stat in ("mean_abs", "p95_abs", "reference_mean_abs")}
    report = dict(counts=counts, audit=audit, layers=marker["settings"]["layers"])
    print(f"Counts: {counts} | Replay audit: {audit}", flush=True)
    if audit["mean_abs"] > .25 * max(audit["reference_mean_abs"], 1e-8):
        raise ValueError("Large final-layer replay discrepancy; inspect checkpoint, precision and chunk size")
    if args.audit_only:
        write(args.output / "report.json", report)
        return
    fit_labels, test_labels = (np.array([r["error"] for r in group], dtype=bool) for group in (fit, test))
    if len(np.unique(fit_labels)) != 2 or len(np.unique(test_labels)) != 2:
        raise ValueError("Fit and test both need correct and incorrect answers; increase subset size")
    fit_values = [np.asarray(r["values"]) for r in fit]
    # Weight each question equally, regardless of answer length.
    center = np.mean([v.mean(axis=0) for v in fit_values], axis=0)
    scale = np.sqrt(np.mean([((v - center) ** 2).mean(axis=0) for v in fit_values], axis=0))
    scale = np.maximum(scale, 1e-8)
    seed = marker["settings"]["seed"]
    groups = [[features(np.asarray(r["values"]), center, scale,
                        int(digest([seed, r["id"]])[:8], 16)) for r in group] for group in (fit, test)]
    scores = {"shannon_drop": np.array([r["shannon_drop"] for r in test])}
    for name in groups[0][0]:
        model = make_pipeline(StandardScaler(), LogisticRegression(C=1., max_iter=1000))
        model.fit([row[name] for row in groups[0]], fit_labels)
        scores[name] = model.decision_function([row[name] for row in groups[1]])
    report["reference"] = "final_radial"
    report["metrics"] = compare(test_labels, scores, "final_radial", args.draws, seed)
    for a, b in (("final_plus_both", "final_plus_probability"),
                 ("final_plus_radial_depth", "final_plus_shuffled_radial"),
                 ("final_plus_radial_depth", "final_plus_unordered_radial")):
        report.setdefault("paired_comparisons", {})[f"{a} vs {b}"] = compare(
            test_labels, {a: scores[a], b: scores[b]}, b, args.draws, seed)[a]
    clean = np.array([r["clean"] for r in test])
    report["clean_counts"] = dict(n=int(clean.sum()), errors=int(test_labels[clean].sum()))
    if len(np.unique(test_labels[clean])) == 2:
        report["clean_metrics"] = compare(test_labels[clean], {k: v[clean] for k, v in scores.items()},
                                          "final_radial", args.draws, seed)
    report["test_radial_profiles"] = {
        label: np.mean([np.asarray(r["values"])[:, :, 0].mean(axis=0)
                        for r in test if r["error"] == error], axis=0).tolist()
        for label, error in (("correct", False), ("error", True))}
    write(args.output / "predictions.json", [
        dict(id=r["id"], error=r["error"], clean=r["clean"],
             scores={name: float(data[i]) for name, data in scores.items()})
        for i, r in enumerate(test)])
    write(args.output / "report.json", report)
    for name, metrics in report["metrics"].items():
        print(f"{name:30s} AUROC={metrics['auroc']:.4f} AP={metrics['ap']:.4f}")


def positive(value):
    value = int(value)
    if value < 1:
        raise argparse.ArgumentTypeError("Use a positive integer")
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    phases = parser.add_subparsers(dest="phase", required=True)
    collect = phases.add_parser("replay")
    collect.add_argument("--source", type=Path, required=True)
    collect.add_argument("--questions", type=Path, required=True)
    collect.add_argument("--model", type=Path, required=True)
    collect.add_argument("--fit", type=positive, default=240)
    collect.add_argument("--test", type=positive, default=360)
    collect.add_argument("--chunk", type=positive, default=64)
    collect.add_argument("--seed", type=positive, default=42)
    evaluate = phases.add_parser("analyze")
    evaluate.add_argument("--draws", type=positive, default=1000)
    evaluate.add_argument("--audit-only", action="store_true")
    for subparser in (collect, evaluate):
        subparser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    (replay if args.phase == "replay" else analyze)(args)


if __name__ == "__main__":
    main()
