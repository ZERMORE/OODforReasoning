"""Full-set MATH and Omni-MATH geometry generation with frozen question splits."""
import argparse
import json
from collections import Counter
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

from ood_repro.data import digest, extract_answer, grade_math, load_examples
from ood_repro.prompting import build_prompt, load_pack
from ood_repro.study_io import check_record, file_hash, independent_output, seal_record
from .omni_pilot import OMNI_SYSTEM, REPO, positive, reference
from .run import question_hash, read, verified_rows, write

SIZES = {"math": 5000, "omni": 4428}
PRE_GRADER_FIX_SHA = "3f04da0c77ef7fc5bca1df4d3c742d39a3a4ab988cb94164926d90e7e0b1aad1"


def prepare(args):
    root = args.dataset
    marker = root/"manifest.json"
    if marker.exists():
        sample = read(marker)
        if sample["task"] != args.task or file_hash(root/"questions.json") != sample["questions_sha256"]:
            raise ValueError("Prepared dataset differs from its manifest")
        print(f"Already prepared: {root}")
        return
    if args.task == "math":
        export = read(args.math_export/"manifest.json")
        source = args.math_export/"test.jsonl"
        if file_hash(source) != export["splits"]["test"]["sha256"]:
            raise ValueError("MATH test file differs from the pinned export")
        revision = export["revision"]
        rows, _ = load_examples("math", "test", str(source), revision)
        for r in rows:
            r["id"] = r.pop("sample_id")
    else:
        from huggingface_hub import HfApi, hf_hub_download
        revision = HfApi().dataset_info(REPO).sha
        source = Path(hf_hub_download(REPO,"test.jsonl",repo_type="dataset",revision=revision))
        rows = []
        with source.open(encoding="utf-8") as stream:
            for i,line in enumerate(stream):
                if not line.strip():
                    continue
                row = json.loads(line)
                answer = (row["answer"] or "").strip()
                scalar = reference(answer)
                rows.append(dict(id=f"omni:{i}",question=row["problem"], options=[],
                                 gold_answer=scalar or answer or None, scalar_reference=bool(scalar),
                                 difficulty=row["difficulty"], domain=row["domain"]))
    if len(rows) != SIZES[args.task]:
        raise ValueError(f"Unexpected {args.task} test split size: {len(rows)}")
    for row in rows:
        key = question_hash(row["question"])
        row["question_hash"] = key
        row["split"] = "fit" if int(digest([42,key])[:8],16)%10 < 4 else "test"
    root.mkdir(parents=True,exist_ok=True)
    write(root/"questions.json",rows)
    write(marker,dict(task=args.task, revision=revision, n=len(rows),
                      source_sha256=file_hash(source), questions_sha256=file_hash(root/"questions.json"),
                      splits=dict(Counter(r["split"] for r in rows))))
    print(f"Prepared {len(rows)} questions at {revision} -> {root}")


def grading(parsed, gold):
    if gold is None:
        return None, "no_reference"
    if parsed == gold:
        return False, "exact"
    if gold.startswith("$") and gold.endswith("$"):
        gold = gold[1:-1].strip()
    try:
        correct, status = grade_math(parsed, gold)
    except KeyError as exc:
        from sympy.core.relational import Unequality

        if exc.args != (Unequality,):
            raise
        return None, "grader_unsupported_unequality"
    if status not in {"exact","symbolic","no_boxed_answer"}:
        return None, status
    return not correct, status


def summary(root, manifest):
    counts = Counter()
    states = Counter()
    elapsed = 0.
    for r in verified_rows(root, manifest):
        state = "ungraded" if r["error"] is None else "wrong" if r["error"] else "correct"
        counts[state] += 1
        states[r["grade_status"]] += 1
        counts["truncated"] += r["stop_reason"] == "max_new_tokens"
        counts["unparsed"] += r["parsed_answer"] is None
        elapsed += r["wall_seconds"]
    write(root/"summary.json",dict(n=manifest["count"], counts=dict(counts), grade_status=dict(states),
                                  average_question_seconds=elapsed/manifest["count"]))



def resume_compatible(old, current):
    if old["count"] != current["count"]:
        return False
    expected = current["settings"]
    if old["signature"] == current["signature"]:
        return old["settings"] == expected
    # Accept only the known predecessor, with every other run setting intact.
    previous_code = {**expected["code"], Path(__file__).name: PRE_GRADER_FIX_SHA}
    previous = {**expected, "code": previous_code}
    return old["settings"] == previous and old["signature"] == digest(previous)


def generate(args):
    import math_verify
    from tqdm import tqdm
    from ood_repro import cli, engine, prompting
    from . import scorer

    data, out = independent_output(args.dataset, args.output)
    sample = read(data/"manifest.json")
    questions = data/"questions.json"
    if sample["task"] != args.task or file_hash(questions) != sample["questions_sha256"]:
        raise ValueError("Prepared sample integrity failure")
    rows = read(questions)
    if args.limit:
        rows = rows[:args.limit]
    checkpoint = args.model.resolve()
    if read(checkpoint/"config.json")["model_type"] != args.model_type:
        raise ValueError("Checkpoint architecture does not match this run")
    files = [Path(m.__file__) for m in (cli, engine, prompting, scorer)] + [Path(__file__)]
    system_prompt = OMNI_SYSTEM if args.task == "omni" else prompting.SYSTEM["math"]
    thinking = False if args.model_type == "qwen3" else None
    settings = dict(sample=sample, selection=digest([r["id"] for r in rows]), model=str(checkpoint),
                    model_config=file_hash(checkpoint/"config.json"), max_tokens=args.max_tokens,
                    dtype="bfloat16", thinking=thinking, temperature=0, device=args.device,
                    system_prompt=system_prompt,
                    code={p.name:file_hash(p) for p in files})
    manifest = dict(settings=settings, signature=digest(settings), count=len(rows), complete=False)
    marker = out/"manifest.json"
    old = read(marker) if marker.exists() else None
    if old and not resume_compatible(old, manifest):
        raise ValueError("Settings changed. Use a new result directory.")
    if old and old["complete"]:
        for _ in verified_rows(out,old):
            pass
        summary(out,old)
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
    if old and old["signature"] != manifest["signature"]:
        manifest["grading_previous_signature"] = old["signature"]
        print("Resuming saved rows with the Unequality grading fix.", flush=True)
    elif old and "grading_previous_signature" in old:
        manifest["grading_previous_signature"] = old["grading_previous_signature"]
    stop = engine.eos_ids(model,tokenizer)
    scorer_instance = scorer.DiagnosticScorer(model,cached_baselines=True)
    pack = load_pack("math")
    (out/"rows").mkdir(parents=True,exist_ok=True)
    write(marker,manifest)
    head_checked = False
    for r in tqdm(rows,desc=f"{args.task}/{args.model_type} Fisher"):
        dest = out/"rows"/(digest(r["id"])+".json")
        if dest.exists():
            check_record(read(dest))
            continue
        start = perf_counter()
        _, prompt, _ = build_prompt(tokenizer, r, "math", pack, enable_thinking=thinking,
                                    system_prompt=system_prompt)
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
        error, status = grading(parsed, r["gold_answer"])
        if status == "grader_unsupported_unequality":
            tqdm.write(f"{r['id']}: saved as ungraded (unsupported symbolic inequality)")
        write(dest, seal_record(dict(**r,error=error,
              parsed_answer=parsed,grade_status=status,prompt_token_ids=prompt,response=response,
              wall_seconds=perf_counter()-start,**scores)))
    summary(out,manifest)
    write(marker,dict(manifest,complete=True))
    print(f"Complete: {len(rows)} questions -> {out}")



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("prepare","generate","summarize"))
    parser.add_argument("--task", choices=tuple(SIZES), required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--math-export", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--model-type", choices=("qwen2","qwen3","llama"))
    parser.add_argument("--max-tokens", type=positive, default=8192)
    parser.add_argument("--limit", type=positive)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if args.phase == "prepare":
        if args.task == "math" and args.math_export is None:
            parser.error("MATH preparation requires --math-export")
        prepare(args)
    elif args.phase == "generate":
        if args.output is None or args.model is None or args.model_type is None:
            parser.error("generation requires --output, --model and --model-type")
        generate(args)
    else:
        if args.output is None:
            parser.error("summarize requires --output")
        manifest = read(args.output/"manifest.json")
        if not manifest["complete"]:
            raise ValueError("Generation is incomplete")
        summary(args.output, manifest)


if __name__ == "__main__":
    main()

