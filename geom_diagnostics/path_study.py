"""Offline Fisher path study on paired GSM8K or labeled ProcessBench traces."""
import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from ood_repro.data import digest
from ood_repro.evidence import evidence_drop
from ood_repro.study_io import check_record,file_hash,seal_record
from .ablation import records,assess
from .extension_analysis import metrics,table,window
from .run import read,verified_rows,write

PATH_KEYS=("euclidean_step","fisher_step","fisher_rao_step")
BASE=("fisher_radial","fisher_normal","nci","shannon_top20")


def inputs(args):
    if args.kind=="format":
        parents=[args.source/v for v in ("free","step")]
        for r in records(parents[0]):
            mate=read(parents[1]/"rows"/(digest(r["id"])+".json"))
            check_record(mate)
            for v in (r,mate):
                yield v["variant"],v
        return
    for r in records(args.source,partial=True):
        if r["split"]=="test":
            yield r["subset"],r


def score(args):
    from ood_repro.cli import environment,load_model
    from ood_repro.engine import replay
    from tqdm import tqdm
    from .extension import process_tokens
    from .path_scorer import PathScorer

    process=args.kind=="processbench"
    original={}
    if process:
        if args.dataset is None:
            raise ValueError("ProcessBench requires --dataset pointing to prepared data.json")
        original={r["id"]:r for r in read(args.dataset)}
    groups=defaultdict(list)
    for group,row in inputs(args):
        if len(row["token_scores"])>=2:
            groups[group].append(row)
    if not process:
        common = set.intersection(*({r["id"] for r in groups.get(v, [])} for v in ("free", "step")))
        groups = {g:[r for r in rows if r["id"] in common] for g,rows in groups.items()}
    # Each format uses the same question ordering; ProcessBench caps each subset.
    chosen=[(g,r) for g,rows in sorted(groups.items()) for r in
            sorted(rows,key=lambda r:digest([42,r["question_hash"],r["id"]]))[:args.limit]]
    if not chosen:
        raise ValueError("No source trajectories")
    root=args.output
    path=root/"manifest.json"
    sc=Path(__file__).with_name("path_scorer.py")
    plan=dict(kind=args.kind,rows=[(g,r["record_hash"]) for g,r in chosen],
              model=str(Path(args.model).resolve()),dtype=args.dtype,attention=args.attention,
              checkpoint=file_hash(Path(args.model)/"config.json"),code=[file_hash(sc),file_hash(Path(__file__))])
    manifest=dict(signature=digest(plan),settings=plan,count=len(chosen),complete=False)
    old=read(path) if path.exists() else None
    if old and old["signature"]!=manifest["signature"]:
        raise ValueError("Replay input changed. Use a new output directory.")
    if old and old["complete"]:
        for _ in verified_rows(root,old):
            pass
        return
    model,tokenizer=load_model(args)
    env=environment(model,tokenizer)
    legacy_root = args.source if process else args.source/"free"
    legacy=read(legacy_root/"manifest.json")
    previous_checkpoint=legacy["settings"].get("checkpoint_config" if process else "checkpoint")
    if previous_checkpoint and previous_checkpoint!=plan["checkpoint"]:
        raise ValueError("Use the checkpoint from the original scoring run")
    legacy_env=legacy.get("environment",{})
    for key in ("model_commit","tokenizer_commit","chat_template_hash"):
        if key in legacy_env and env[key]!=legacy_env[key]:
            raise ValueError(f"Replay model/tokenizer mismatch: {key}")
    manifest["environment"]=env
    if old and any(old["environment"].get(k)!=env[k] for k in ("packages","cuda","gpu","chat_template_hash")):
        raise ValueError("Resume environment differs")
    root.mkdir(parents=True,exist_ok=True)
    write(path,manifest)
    (root/"rows").mkdir(exist_ok=True)
    for group,row in tqdm(chosen,desc=args.kind):
        key=f"{group}/{row['id']}"
        dest=root/"rows"/(digest(key)+".json")
        if dest.exists():
            check_record(read(dest))
            continue
        source=row["token_scores"]
        if process:
            raw=original[row["id"]]
            if digest(raw)!=row["source_hash"]:
                raise ValueError("Prepared solution differs from the scored source")
            ids,steps=process_tokens(tokenizer,raw["steps"])
            if steps!=[t["step"] for t in source]:
                raise ValueError("Step mapping differs from the saved source")
            prompt=tokenizer.apply_chat_template([{"role":"user","content":raw["question"]}],
                                                 tokenize=True,add_generation_prompt=True)
            stops=()
        else:
            ids,prompt,stops=row["generated_token_ids"],row["prompt_token_ids"],row["stop_ids"]
        result=replay(model,prompt,ids,PathScorer(None),stop_ids=stops,save_tokens=True)
        trace=result["token_scores"]
        if [(t["position"],t["token_id"]) for t in trace]!=[(t["position"],t["token_id"]) for t in source]:
            raise ValueError(f"Path replay differs at token alignment: {key}")
        transitions=[]
        for i,current in enumerate(trace[1:],1):
            previous=source[i-1]
            if current["position"]!=previous["position"]+1:
                raise ValueError("Path replay requires contiguous scored tokens")
            transitions.append(dict(position=previous["position"],available_position=current["position"],
                               step=previous.get("step"),role=previous.get("role"),
                               scores=current["scores"]))
        write(dest,seal_record(dict(id=key,question_hash=row["question_hash"],group=group,
              error=row["first_error"]>=0 if process else row["error"],
              first_error=row.get("first_error"),token_scores=transitions,
              baseline_trace=[dict(step=t.get("step"),scores={k:t["scores"][k] for k in BASE}) for t in source])))
    for _ in verified_rows(root,manifest):
        pass
    write(path,dict(manifest,complete=True))


def locate(series,steps,gold,width):
    _,start,width=window(series,width)
    idx=np.flatnonzero(steps==gold)
    if not len(idx):
        return None
    a,b=idx.min(),idx.max()
    available=len(series)-width+1
    chance=max(0,min(b,available-1)-max(0,a-width+1)+1)/available
    hit=bool(np.any((idx>=start)&(idx<start+width)))
    return (hit,chance,"overlap" if hit else "before" if start+width<=a else "after")


def analyze(args):
    policy=read(args.policy)
    manifest=read(args.output/"manifest.json")
    process=manifest["settings"]["kind"]=="processbench"
    groups=defaultdict(list)
    loc=defaultdict(list)
    approx, transition_stats = [], []
    for row in records(args.output):
        trace=row["token_scores"]
        base=row["baseline_trace"]
        partitions = defaultdict(list)
        for token in trace:
            partitions["winner_changed" if token["scores"]["winner_changed"] else "winner_same"].append(token)
            if token.get("role") is not None:
                partitions["role/"+token["role"]].append(token)
        for kind, tokens in partitions.items():
            transition_stats.append(dict(id=row["id"],group=row["group"],kind=kind,n=len(tokens),
                **{k:float(np.mean([t["scores"][k] for t in tokens])) for k in PATH_KEYS}))
        features={"token_count":len(trace)}
        for key in (*PATH_KEYS,*BASE):
            path=key in PATH_KEYS
            series=trace if path else base
            raw=np.array([v["scores"][key] for v in series])
            risk=raw if path else -policy["signs"][key]*raw
            features.update({f"{key}/mean":float(risk.mean()),f"{key}/max":float(risk.max()),
                             f"{key}/w64":window(risk,64)[0]})
            if path:
                features[f"{key}/sum"]=float(risk.sum())
                features[f"{key}/mean_square"]=float(np.mean(risk**2))
            elif key=="shannon_top20":
                features[f"{key}/evidence_drop"]=evidence_drop(raw)[0]
            if process and row["error"]:
                steps=np.array([s["step"] if s["step"] is not None else -1 for s in series])
                for width in (32,64,128):
                    result=locate(risk,steps,row["first_error"],width)
                    if result:
                        for group in ("all",row["group"]):
                            loc[group,key,width].append(result)
        for group in ("all",row["group"]):
            groups[group].append((row,features))
        a=np.array([t["scores"]["fisher_step"] for t in trace])
        b=np.array([t["scores"]["fisher_rao_step"] for t in trace])
        approx.append(dict(id=row["id"],group=row["group"],n=len(a),mae=float(np.mean(abs(a-b))),
                           median_exact=float(np.median(b)),p90_exact=float(np.quantile(b,.9))))
    result,ci=[],[]
    for group,items in groups.items():
        rows,fs=zip(*items)
        scores={k:[r[k] for r in fs] for k in fs[0]}
        labels=[int(r["error"]) for r in rows]
        for k,v in scores.items():
            result.append(dict(group=group,method=k,n=len(rows),errors=sum(labels),**metrics(labels,v)))
        comps={k:[(1,k),(-1,b)] for k,b in (
              ("fisher_step/mean","euclidean_step/mean"),("fisher_rao_step/mean","euclidean_step/mean"),
              ("fisher_step/w64","fisher_radial/w64"))}
        ci.extend(dict(group=group,**r) for r in assess([dict(r,label=int(r["error"])) for r in rows],
                  scores,comps,args.bootstrap))
    table(args.output/"path-metrics.csv",result)
    table(args.output/"path-paired.csv",ci)
    table(args.output/"path-approximation.csv",approx)
    table(args.output/"path-strata.csv",transition_stats)
    table(args.output/"path-localization.csv",[dict(group=g,method=k,width=w,n=len(items),
          hit=float(np.mean([i[0] for i in items])),random_hit=float(np.mean([i[1] for i in items])),
          before=sum(i[2]=="before" for i in items),after=sum(i[2]=="after" for i in items))
          for (g,k,w),items in loc.items()])


def main():
    from ood_repro.cli import model_args
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="phase",required=True)
    gpu=sub.add_parser("score")
    gpu.add_argument("--kind",choices=("format","processbench"),required=True)
    gpu.add_argument("--source",type=Path,required=True)
    gpu.add_argument("--dataset",type=Path)
    gpu.add_argument("--limit",type=int,default=40,help="Pilot cap per prompt format or ProcessBench subset")
    model_args(gpu)
    gpu.set_defaults(action=score,local_files_only=True)
    cpu=sub.add_parser("analyze")
    cpu.add_argument("--policy",type=Path,required=True)
    cpu.add_argument("--bootstrap",type=int,default=1000)
    cpu.set_defaults(action=analyze)
    for s in (gpu,cpu):
        s.add_argument("--output",type=Path,required=True)
    args=p.parse_args()
    if args.phase=="score" and (not args.model or args.limit<1):
        p.error("Need a local model and a positive limit")
    args.action(args)


if __name__=="__main__":
    main()
