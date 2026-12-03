"""Same-question Qwen3 transfer of the G1 radial and normal Fisher scores."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from ood_repro.data import digest, extract_answer, grade_math
from ood_repro.prompting import build_prompt, load_pack
from ood_repro.study_io import check_record, file_hash, independent_output, seal_record
from .run import question_hash, read, verified_rows, write

SIGNS = {"fisher_radial": 1, "fisher_normal": 1, "logit_margin": -1, "shannon_top20": -1}


def generate_job(args):
    from tqdm import tqdm
    from ood_repro import engine
    from ood_repro.cli import environment, load_model
    from . import scorer

    baseline, out = independent_output(args.baseline, args.output)
    raw, _ = independent_output(args.source, args.output)
    prior = read(baseline/"manifest.json")
    if not prior["complete"]:
        raise ValueError("Expected completed G1 baseline")
    manifest = read(raw/"manifest.json")
    cfg = manifest["config"]
    if cfg["task"] != args.task:
        raise ValueError("Raw predictions belong to a different task")
    pack = load_pack(args.task, args.prompt_file)
    if digest(pack) != manifest["pack_hash"]:
        raise ValueError("Prompt pack differs from the original run")
    audited = {r["id"]: r for r in verified_rows(baseline, prior)
               if r["split"] == "test" and "excluded" not in r}
    order = sorted(audited, key=lambda k: digest([42,k]))
    ids = order[:args.limit] if args.limit else order
    selected = set(ids)
    examples = {}
    with (raw/"predictions.jsonl").open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            key = row["sample_id"]
            if key in selected:
                if key in examples or digest(row) != audited[key]["source_hash"]:
                    raise ValueError(f"Source record differs from G1: {key}")
                examples[key] = {k:row[k] for k in ("question","options","gold_answer")}
    if not ids or selected != examples.keys():
        raise ValueError("Could not recover every selected test question")
    model_path = Path(args.model).resolve()
    config_path = model_path/"config.json"
    if read(config_path)["model_type"] != "qwen3":
        raise ValueError("Expected a local Qwen3 checkpoint")
    if cfg["temperature"] != 0 or cfg["prompt_mode"] != "chat":
        raise ValueError("This comparison expects the original greedy chat protocol")
    code = [Path(__file__), Path(scorer.__file__), Path(engine.__file__)]
    settings = dict(task=args.task, checkpoint=str(model_path), checkpoint_config=file_hash(config_path),
                    source=manifest["signature"], baseline=prior["signature"],
                    selection=digest([audited[k]["record_hash"] for k in ids]),
                    thinking=False, device=args.device,
                    code={p.name:file_hash(p) for p in code})
    plan = dict(signature=digest(settings), settings=settings, count=len(ids), complete=False)
    path = out/"manifest.json"
    old = read(path) if path.exists() else None
    if old and old["signature"] != plan["signature"]:
        raise ValueError("Use a new output directory when inputs/settings change")
    if old and old["complete"]:
        for _ in verified_rows(out, old):
            pass
        print(f"Already complete: {out}")
        return
    if not old and out.exists() and any(out.iterdir()):
        raise ValueError("Nonempty output without a manifest")
    if args.task == "math":
        import math_verify  # Required by symbolic grading.
    model, tokenizer = load_model(SimpleNamespace(model=str(model_path), dtype=cfg["dtype"],
                                  attention=cfg["attention"], device=args.device, model_revision="main",
                                  tokenizer_revision=None, local_files_only=True, seed=cfg["seed"]))
    env = environment(model, tokenizer)
    for key in ("packages","implementation_hash","chat_template_hash","cuda","gpu"):
        if old and old["environment"][key] != env[key]:
            raise ValueError(f"Resume environment changed: {key}")
    plan["environment"] = env
    stop = engine.eos_ids(model, tokenizer)
    diagnostic = scorer.DiagnosticScorer(model, cached_baselines=True)
    (out/"rows").mkdir(parents=True, exist_ok=True)
    write(path, plan)
    for index, key in enumerate(tqdm(ids, desc="Qwen3 Fisher")):
        dest = out/"rows"/(digest(key)+".json")
        if dest.exists():
            check_record(read(dest))
            continue
        example = examples[key]
        _, prompt, prompt_meta = build_prompt(tokenizer, example, args.task, pack, cfg["prompt_mode"],
                                               enable_thinking=False)
        if index == 0:
            engine.check_head(model, prompt)
        diagnostic.begin_trajectory(())
        result = engine.generate(model, prompt, diagnostic, max_new_tokens=cfg["max_new_tokens"],
                                 temperature=cfg["temperature"], top_p=cfg["top_p"],
                                 seed=cfg["seed"]+index, stop_ids=stop,
                                 include_eos=cfg["include_eos"], save_tokens=True)
        response = tokenizer.decode(result["generated_token_ids"], skip_special_tokens=True)
        parsed = extract_answer(response, args.task)
        if args.task == "math":
            correct, grade_status = grade_math(parsed, example["gold_answer"])
        else:
            correct, grade_status = parsed == example["gold_answer"], None
        write(dest, seal_record(dict(id=key, question_hash=question_hash(example["question"]),
            baseline_hash=audited[key]["record_hash"], error=not correct, parsed_answer=parsed,
            grade_status=grade_status, prompt_sha=prompt_meta["prompt_hash"], prompt_token_ids=prompt,
            response=response, **result)))
    for _ in verified_rows(out, plan):
        pass
    write(path, dict(plan, complete=True))
    print(f"Complete: {len(ids)} questions -> {out}")


def analyze(args):
    from .ablation import assess
    from .extension_analysis import metrics, table, window

    root = args.output
    run = read(root/"manifest.json")
    old = read(args.baseline/"manifest.json")
    if not run["complete"] or not old["complete"] or run["settings"]["baseline"] != old["signature"]:
        raise ValueError("Expected complete runs with matching baseline provenance")
    rows = list(verified_rows(root, run))
    prior = {r["id"]:r for r in verified_rows(args.baseline, old) if r["split"]=="test"}
    result, paired, counts = [], [], {}
    for tag, source in (("qwen3",rows), ("qwen25",[prior[r["id"]] for r in rows])):
        cohort = [dict(label=int(r["error"]), question_hash=r["question_hash"]) for r in source]
        labels = [x["label"] for x in cohort]
        counts[tag] = dict(n=len(source), errors=sum(labels),
                           scored=sum(bool(r["token_scores"]) for r in source))
        if tag=="qwen3":
            counts[tag].update(parse_failures=sum(r["parsed_answer"] is None for r in source),
                               truncated=sum(r["stop_reason"]=="max_new_tokens" for r in source))
        values = {}
        for key, sign in SIGNS.items():
            traces = [sign*np.array([t["scores"][key] for t in r["token_scores"]]) for r in source]
            values[f"{key}/mean"] = [float(t.mean()) if len(t) else None for t in traces]
            for w in (32,64,128):
                values[f"{key}/w{w}"] = [window(t,w)[0] if len(t) else None for t in traces]
        kept = [i for i,r in enumerate(source) if r["token_scores"]]
        if not kept:
            continue
        y = [labels[i] for i in kept]
        valid = {k:[v[i] for i in kept] for k,v in values.items()}
        for k,v in valid.items():
            result.append(dict(model=tag, method=k, n=len(y), errors=sum(y), **metrics(y,v)))
        comparisons = {}
        for k in valid:
            feature, view = k.split("/")
            if feature.startswith("fisher_"):
                for control in ("logit_margin", "shannon_top20"):
                    other = f"{control}/{view}"
                    comparisons[f"{k} vs {other}"] = [(1,k),(-1,other)]
        paired.extend(dict(model=tag, **r) for r in assess([cohort[i] for i in kept],
                                                          valid, comparisons, args.bootstrap))
    dest = root/"analysis"
    dest.mkdir(exist_ok=True)
    table(dest/"metrics.csv", result)
    table(dest/"paired.csv", paired)
    write(dest/"summary.json", dict(coverage=counts, signs=SIGNS,
          label="Each model is graded on its own answer to the same question."))
    print(f"Analysis complete: {dest}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=("generate","analyze"))
    p.add_argument("--task", choices=("gsm8k","math"), required=True)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--baseline", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--model", type=Path)
    p.add_argument("--prompt-file", type=Path)
    p.add_argument("--device", default="cuda")
    p.add_argument("--limit", type=int)
    p.add_argument("--bootstrap", type=int, default=1000)
    args = p.parse_args()
    if args.phase == "generate" and (args.model is None or (args.limit is not None and args.limit<=0)):
        p.error("generation needs --model and a positive --limit if supplied")
    (generate_job if args.phase=="generate" else analyze)(args)


if __name__ == "__main__":
    main()

