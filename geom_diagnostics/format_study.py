"""Paired GSM8K prompt-format experiment using the prior source questions."""
import argparse
import re
from pathlib import Path

import numpy as np

from ood_repro.data import digest, extract_answer, number, question_key
from ood_repro.study_io import check_record,file_hash,seal_record,source_run
from .extension_analysis import metrics,table
from .run import read,write

VARIANTS = {
    "free":"Write your reasoning in your usual prose.",
    "step":"Write each reasoning step on a separate line prefixed with Step 1:, Step 2:, and so on.",
}
SIGNALS = ("norm","fisher_radial","varentropy_sqrt","fisher_normal","angle_boundary")
MARKER = re.compile(r"(?im)^\s*Step\s+(\d+)\s*:")
ANSWER = re.compile(r"(?im)^[ \t]*The answer is\s+")


def roles(text,offsets):
    # Mask explicit markers and the final answer, while leaving the reasoning prose untouched.
    markers = [(m.start(),m.end()) for m in MARKER.finditer(text)]
    endings = list(ANSWER.finditer(text))
    answer_start = endings[-1].start() if endings else None
    kinds = []
    for a,b in offsets:
        if answer_start is not None and b > answer_start:
            kinds.append("answer")
        elif any(max(a,x)<min(b,y) for x,y in markers) or not text[a:b].strip():
            kinds.append("format")
        else:
            kinds.append("body")
    return kinds,[int(m[1]) for m in MARKER.finditer(text)]


def generate_pair(args):
    from ood_repro.cli import environment,load_model
    from ood_repro.engine import eos_ids,generate
    from step_ood.token_alignment import original_token_offsets
    from tqdm import tqdm
    from .scorer import DiagnosticScorer

    source, rows = source_run(args.source)
    by_question = {}
    for row in rows:
        key = question_key(row["question"])
        if key in by_question:
            raise ValueError("Repeated question in GSM8K source")
        by_question[key] = row
    selected = sorted(by_question, key=lambda k:digest([args.seed,k]))[:args.limit]
    out = args.output/args.variant
    manifest_path = out/"manifest.json"
    plan = dict(source=source["signature"],ids=selected,variant=args.variant,
                instructions=VARIANTS[args.variant],seed=args.seed,max_tokens=args.max_new_tokens,
                model=str(Path(args.model).resolve()),dtype=args.dtype,attention=args.attention,
                checkpoint=file_hash(Path(args.model)/"config.json"),code=file_hash(Path(__file__)))
    manifest = dict(signature=digest(plan),settings=plan,count=len(selected),complete=False)
    saved = read(manifest_path) if manifest_path.exists() else None
    if saved and saved["signature"] != manifest["signature"]:
        raise ValueError("Settings changed. Use a new output directory.")
    if saved and saved["complete"]:
        from .run import verified_rows
        for _ in verified_rows(out,saved):
            pass
        print(f"Already complete: {out}",flush=True)
        return
    model, tokenizer = load_model(args)
    env = environment(model,tokenizer)
    for k in ("packages","cuda","gpu","chat_template_hash"):
        if saved and env[k]!=saved["environment"][k]:
            raise ValueError(f"Resume environment differs: {k}")
    manifest["environment"] = env
    out.mkdir(parents=True,exist_ok=True)
    write(manifest_path,manifest)
    (out/"rows").mkdir(exist_ok=True)
    stops=eos_ids(model,tokenizer)
    scorer=DiagnosticScorer(model,cached_baselines=True,seed=args.seed)
    for key in tqdm(selected,desc=args.variant):
        row=by_question[key]
        path=out/"rows"/(digest(key)+".json")
        if path.exists():
            check_record(read(path))
            continue
        system = ("Solve the math problem. "+VARIANTS[args.variant]+
                  " End with a separate line exactly like: The answer is <number>.")
        prompt=tokenizer.apply_chat_template([{"role":"system","content":system},
                    {"role":"user","content":row["question"]}],tokenize=True,add_generation_prompt=True)
        scorer.begin_trajectory()
        res=generate(model,prompt,scorer,stop_ids=stops,max_new_tokens=args.max_new_tokens,
                     seed=args.seed,save_tokens=True)
        tokens=res["generated_token_ids"]
        visible=tokens[:-1] if tokens[-1] in stops else tokens
        if visible:
            text,offsets,_=original_token_offsets(tokenizer,visible)
            types,steps=roles(text,offsets)
        else:
            text,types,steps="",[],[]
        trace=res["token_scores"]
        for t in trace:
            t["role"]=types[t["position"]]
        answer=extract_answer(text,"gsm8k")
        gold=number(str(row["gold_answer"]))
        if gold is None:
            raise ValueError(f"Invalid gold answer for {key}")
        write(path,seal_record(dict(id=key,question_hash=key,source_id=row["sample_id"],variant=args.variant,
              gold=gold,answer=answer,error=answer!=gold,step_extraction_ok=bool(steps) and steps==list(range(1,len(steps)+1)),
              stop_reason=res["stop_reason"],response=text,prompt_token_ids=prompt,generated_token_ids=tokens,
              stop_ids=sorted(stops),token_scores=trace)))
    from .run import verified_rows
    for _ in verified_rows(out,manifest):
        pass
    write(manifest_path,dict(manifest,complete=True))


def features(row,body):
    ts=[t["scores"] for t in row["token_scores"] if not body or t["role"]=="body"]
    if not ts:
        return None
    result={k:float(np.mean([t[k] for t in ts])) for k in SIGNALS if k!="varentropy_sqrt"}
    result["varentropy_sqrt"]=float(np.mean([t["norm"]*t["fisher_radial"] for t in ts]))
    return result


def analyze(args):
    from .ablation import records
    rows={v:{r["id"]:r for r in records(args.output/v)} for v in VARIANTS}
    if set(rows["free"])!=set(rows["step"]):
        raise ValueError("Format variants must use the same question IDs")
    pairs=[(row,rows["step"][k]) for k,row in rows["free"].items()]
    args.output.mkdir(exist_ok=True,parents=True)
    write(args.output/"format-summary.json",{v:dict(count=len(items),errors=sum(r["error"] for r in items.values()),
          unparsed=sum(r["answer"] is None for r in items.values()),
          truncated=sum(r["stop_reason"]=="max_new_tokens" for r in items.values()),
          step_extracted=sum(r["step_extraction_ok"] for r in items.values()))
          for v,items in rows.items()})
    result, delta = [], []
    for scope,source in (("all",pairs),("both_parsed",[(a,b) for a,b in pairs if a["answer"] and b["answer"]]),
                         ("both_parsed_step_ok",[(a,b) for a,b in pairs if a["answer"] and b["answer"] and b["step_extraction_ok"]]),
                         ("length_matched",[(a,b) for a,b in pairs if min(len(a["token_scores"]),len(b["token_scores"])) and
                           max(len(a["token_scores"]),len(b["token_scores"]))<=1.25*min(len(a["token_scores"]),len(b["token_scores"]))])):
        for body in (False,True):
            valid=[(a,b,x,y) for a,b in source if (x:=features(a,body)) and (y:=features(b,body))]
            detail=[]
            for i,variant in enumerate(VARIANTS):
                labels=[int(pair[i]["error"]) for pair in valid]
                for name in SIGNALS:
                    values=[pair[i+2][name] for pair in valid]
                    result.append(dict(scope=scope,body=body,variant=variant,signal=name,n=len(labels),
                                  errors=sum(labels),score_mean=float(np.mean(values)) if values else None,
                                  **metrics(labels,values)))
            for a,b,x,y in valid:
                detail.append(dict(question_hash=a["id"],free_error=a["error"],step_error=b["error"],
                              free_len=len(a["token_scores"]),step_len=len(b["token_scores"]),
                              **{f"{v}_{k}":f[k] for v,f in (("free",x),("step",y)) for k in SIGNALS}))
            if scope=="all":
                table(args.output/f"paired-questions-{'body' if body else 'all'}.csv",detail)
            rng=np.random.default_rng(42)
            if not detail:
                continue
            from sklearn.metrics import roc_auc_score
            a=np.array([r["free_error"] for r in detail])
            b=np.array([r["step_error"] for r in detail])
            x=np.array([r["free_fisher_radial"] for r in detail])
            y=np.array([r["step_fisher_radial"] for r in detail])
            for i in range(args.bootstrap):
                ix=rng.integers(len(a),size=len(a))
                if len(set(a[ix]))==len(set(b[ix]))==2:
                    delta.append((scope,body,roc_auc_score(a[ix],x[ix]),roc_auc_score(b[ix],y[ix])))
    table(args.output/"format-metrics.csv",result)
    summary=[]
    for scope,body in sorted({(r[0],r[1]) for r in delta}):
        ds=np.asarray([[r[2],r[3],r[3]-r[2]] for r in delta if r[:2]==(scope,body)])
        for i,name in enumerate(("free","step","step_minus_free")):
            low,high=np.quantile(ds[:,i],[.025,.975])
            summary.append(dict(scope=scope,body=body,measure=name,draws=len(ds),ci_low=low,ci_high=high))
    table(args.output/"radial-sign-bootstrap.csv",summary)


def main():
    from ood_repro.cli import model_args
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="phase",required=True)
    run=sub.add_parser("generate")
    run.add_argument("--source",type=Path,required=True)
    run.add_argument("--variant",choices=VARIANTS,required=True)
    run.add_argument("--limit",type=int,default=500)
    run.add_argument("--max-new-tokens",type=int,default=768)
    run.add_argument("--seed",type=int,default=42)
    model_args(run)
    run.set_defaults(local_files_only=True,action=generate_pair)
    cpu=sub.add_parser("analyze")
    cpu.add_argument("--bootstrap",type=int,default=1000)
    cpu.set_defaults(action=analyze)
    for cmd in (run,cpu):
        cmd.add_argument("--output",type=Path,required=True)
    args=p.parse_args()
    if args.phase=="generate" and min(args.limit,args.max_new_tokens)<1:
        p.error("Positive limit and generation budget required")
    args.action(args)


if __name__=="__main__":
    main()
