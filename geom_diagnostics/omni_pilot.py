"""Stratified Omni-MATH pilot with Qwen3 and online directional Fisher."""
import argparse
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np

from ood_repro.data import digest, extract_answer, grade_math
from ood_repro.prompting import build_prompt, load_pack
from ood_repro.study_io import check_record, file_hash, independent_output, seal_record
from .model_transfer import SIGNS
from .run import question_hash, read, verified_rows, write

REPO = "KbsdJames/Omni-MATH"
OMNI_SYSTEM = (
    r"Solve the problem in English. Give a concise derivation with only the essential steps. "
    r"Once you have the answer, end with one line containing the final answer in \boxed{}. "
    r"Do not repeat the derivation or continue after the boxed answer."
)
SCALAR = re.compile(r"[+-]?(?:\d+(?:\.\d+)?|\d+\s*/\s*[1-9]\d*|\\(?:d?frac|tfrac)\s*\{[+-]?\d+\}\s*\{[1-9]\d*\})")


def reference(answer):
    value = answer.strip()
    if value.startswith("$") and value.endswith("$"):
        value = value[1:-1].strip()
    return value if SCALAR.fullmatch(value) else None


def select(path, size):
    groups = defaultdict(list)
    seen = set()
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            row = json.loads(line)
            answer = reference(row["answer"] or "")
            difficulty = float(row["difficulty"])
            question = row["problem"].strip()
            if not answer or not question or not math.isfinite(difficulty):
                continue
            key = question_hash(question)
            if key in seen:
                continue
            seen.add(key)
            group = "low" if difficulty <= 4 else "mid" if difficulty <= 6 else "high"
            groups[group].append(dict(id=key, question=question, options=[], gold_answer=answer,
                                      difficulty=difficulty, stratum=group))
    if sum(map(len, groups.values())) < size or len(groups) != 3:
        raise ValueError("Not enough eligible Omni-MATH items across difficulty bands")
    for group in groups.values():
        group.sort(key=lambda row: digest([42, row["id"]]), reverse=True)
    selected = []
    while len(selected) < size:
        for key in ("low","mid","high"):
            if groups[key] and len(selected) < size:
                selected.append(groups[key].pop())
    return selected, len(seen)


def prepare(args):
    from huggingface_hub import HfApi, hf_hub_download

    root = args.dataset
    path = root/"manifest.json"
    if path.exists():
        existing = read(path)
        if (existing["repo"] != REPO or existing["size"] != args.size
                or file_hash(root/"questions.json") != existing["questions_sha256"]):
            raise ValueError("Prepared sample differs. Use a new OMNI_DATA directory.")
        print(f"Prepared sample already available: {root}")
        return
    sha = HfApi().dataset_info(REPO).sha
    source = Path(hf_hub_download(REPO, "test.jsonl", repo_type="dataset", revision=sha))
    rows, eligible = select(source, args.size)
    root.mkdir(parents=True, exist_ok=True)
    write(root/"questions.json", rows)
    write(path, dict(repo=REPO, revision=sha, source_sha256=file_hash(source), size=len(rows),
                     eligible=eligible, seed=42, strata=dict(Counter(r["stratum"] for r in rows)),
                     questions_sha256=file_hash(root/"questions.json")))
    print(f"Prepared {len(rows)} questions at {sha} -> {root}")


def generate(args):
    import math_verify
    from tqdm import tqdm
    from ood_repro import cli, engine, prompting
    from . import scorer

    data, out = independent_output(args.dataset, args.output)
    sample = read(data/"manifest.json")
    questions = data/"questions.json"
    if sample["repo"] != REPO or file_hash(questions) != sample["questions_sha256"]:
        raise ValueError("Prepared sample integrity failure")
    rows = read(questions)
    if args.limit:
        rows = rows[:args.limit]
    checkpoint = args.model.resolve()
    if read(checkpoint/"config.json")["model_type"] != "qwen3":
        raise ValueError("Expected a Qwen3 checkpoint")
    files = [Path(m.__file__) for m in (cli, engine, prompting, scorer)] + [Path(__file__)]
    settings = dict(sample=sample, selection=digest([r["id"] for r in rows]), model=str(checkpoint),
                    model_config=file_hash(checkpoint/"config.json"), max_tokens=args.max_tokens,
                    dtype="bfloat16", thinking=False, temperature=0, device=args.device,
                    system_prompt=OMNI_SYSTEM,
                    code={p.name:file_hash(p) for p in files})
    manifest = dict(settings=settings, signature=digest(settings), count=len(rows), complete=False)
    marker = out/"manifest.json"
    old = read(marker) if marker.exists() else None
    if old and old["signature"] != manifest["signature"]:
        raise ValueError("Settings changed. Use a new OMNI_RESULT directory.")
    if old and old["complete"]:
        for _ in verified_rows(out,old):
            pass
        print(f"Already complete: {out}")
        return
    if not old and out.exists() and any(out.iterdir()):
        raise ValueError("Nonempty result directory without manifest")
    model, tokenizer = cli.load_model(SimpleNamespace(model=str(checkpoint), dtype="bfloat16",
        attention="sdpa", device=args.device, model_revision="main", tokenizer_revision=None,
        local_files_only=True, seed=42))
    env = cli.environment(model,tokenizer)
    if old and any(old["environment"][k] != env[k] for k in
                   ("packages","cuda","gpu","implementation_hash","chat_template_hash")):
        raise ValueError("Resume environment changed")
    manifest["environment"] = env
    stop = engine.eos_ids(model,tokenizer)
    scorer_instance = scorer.DiagnosticScorer(model,cached_baselines=True)
    pack = load_pack("math")
    (out/"rows").mkdir(parents=True,exist_ok=True)
    write(marker,manifest)
    head_checked = False
    for r in tqdm(rows,desc="Omni-MATH Fisher"):
        dest = out/"rows"/(digest(r["id"])+".json")
        if dest.exists():
            check_record(read(dest))
            continue
        start = perf_counter()
        _, prompt, _ = build_prompt(tokenizer, r, "math", pack, enable_thinking=False,
                                    system_prompt=OMNI_SYSTEM)
        context = model.config.max_position_embeddings
        if len(prompt) + args.max_tokens > context:
            raise ValueError(f"Prompt and token budget exceed context for {r['id']}")
        if not head_checked:
            engine.check_head(model,prompt)
            head_checked = True
        scorer_instance.begin_trajectory(())
        scores = engine.generate(model,prompt,scorer_instance,max_new_tokens=args.max_tokens,
                                 seed=42,stop_ids=stop,save_tokens=True)
        response = tokenizer.decode(scores["generated_token_ids"],skip_special_tokens=True)
        parsed = extract_answer(response,"math")
        correct, status = grade_math(parsed,r["gold_answer"])
        write(dest, seal_record(dict(**r,question_hash=r["id"],error=not correct,
              parsed_answer=parsed,grade_status=status,prompt_token_ids=prompt,response=response,
              wall_seconds=perf_counter()-start,**scores)))
    for _ in verified_rows(out,manifest):
        pass
    write(marker,dict(manifest,complete=True))
    print(f"Complete: {len(rows)} questions -> {out}")


def analyze(args):
    from .ablation import assess
    from .extension_analysis import metrics, table, window

    run = read(args.output/"manifest.json")
    if not run["complete"]:
        raise ValueError("Complete generation before analysis")
    rows = list(verified_rows(args.output,run))
    clean = [r for r in rows if r["stop_reason"] != "max_new_tokens" and
             r["grade_status"] in {"exact","symbolic"}]
    dest = args.output/"analysis"
    dest.mkdir(exist_ok=True)
    results, comparisons, summaries = [], [], {}
    for group, cohort in (("all",rows),("parsed_nontruncated",clean)):
        kept = [r for r in cohort if r["token_scores"]]
        summaries[group] = dict(n=len(cohort), correct=sum(not r["error"] for r in cohort),
                                scored=len(kept), errors=sum(r["error"] for r in cohort),
                                strata=dict(Counter(r["stratum"] for r in cohort)))
        if not kept:
            continue
        labels = [int(r["error"]) for r in kept]
        values = {"length":[len(r["generated_token_ids"]) for r in kept]}
        pairs = {}
        for name, sign in SIGNS.items():
            trace = [sign*np.asarray([s["scores"][name] for s in r["token_scores"]]) for r in kept]
            values[f"{name}/mean"] = [float(x.mean()) for x in trace]
            for width in (32,64,128):
                values[f"{name}/w{width}"] = [window(x,width)[0] for x in trace]
            if name.startswith("fisher_"):
                for view in ("mean","w32","w64","w128"):
                    for other in ("logit_margin","shannon_top20"):
                        a,b = f"{name}/{view}",f"{other}/{view}"
                        pairs[f"{a} vs {b}"] = [(1,a),(-1,b)]
        for key,v in values.items():
            results.append(dict(group=group,method=key,n=len(labels),errors=sum(labels),**metrics(labels,v)))
        inputs = [dict(label=y,question_hash=r["id"]) for y,r in zip(labels,kept)]
        comparisons.extend(dict(group=group,**r) for r in assess(inputs,values,pairs,args.bootstrap))
    table(dest/"metrics.csv",results)
    table(dest/"paired.csv",comparisons)
    elapsed = sum(r["wall_seconds"] for r in rows)
    write(dest/"summary.json",dict(cohorts=summaries, grade_status=dict(Counter(r["grade_status"] for r in rows)),
          parse_failure=sum(r["parsed_answer"] is None for r in rows),
          truncated=sum(r["stop_reason"]=="max_new_tokens" for r in rows),
          mean_generated_tokens=float(np.mean([len(r["generated_token_ids"]) for r in rows])),
          total_question_seconds=elapsed, mean_seconds_per_question=elapsed/len(rows),
          signs=SIGNS, bootstrap=args.bootstrap))
    print(f"Analysis complete: {dest}")


def positive(raw):
    x = int(raw)
    if x < 1:
        raise argparse.ArgumentTypeError("requires a positive integer")
    return x


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase",choices=("prepare","generate","analyze"))
    parser.add_argument("--dataset",type=Path,required=True)
    parser.add_argument("--output",type=Path)
    parser.add_argument("--model",type=Path)
    parser.add_argument("--size",type=positive,default=100)
    parser.add_argument("--max-tokens",type=positive,default=4096)
    parser.add_argument("--device",default="cuda")
    parser.add_argument("--limit",type=positive)
    parser.add_argument("--bootstrap",type=positive,default=1000)
    args = parser.parse_args()
    if args.phase != "prepare" and not args.output:
        parser.error("--output is required for generate/analyze")
    if args.phase == "generate" and not args.model:
        parser.error("--model is required for generate")
    {"prepare":prepare,"generate":generate,"analyze":analyze}[args.phase](args)


if __name__ == "__main__":
    main()

