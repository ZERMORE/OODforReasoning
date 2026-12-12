"""One teacher-forced replay for MATH Fisher projection and path experiments."""
import argparse
import re
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from geom_diagnostics.run import read, verified_rows, write
from ood_repro.data import digest
from ood_repro.study_io import check_record, file_hash, independent_output, seal_record

VAR_FLOOR = 1e-12
NET_FLOOR = 1e-8
NET_RELATIVE_FLOOR = 1e-6


def paragraph_cuts(tokenizer, ids):
    from step_ood.token_alignment import original_token_offsets

    content, offsets, alignment = original_token_offsets(tokenizer, ids)
    ends = np.asarray([end for _, end in offsets])
    boundaries = [match.end() for match in re.finditer(r"\n[ \t]*\n+", content)]
    cuts = np.searchsorted(ends, boundaries, side="left") + 1
    return sorted({0, len(ids), *(int(c) for c in cuts if c < len(ids))}), alignment["method"]


def weighted_norm(p, delta):
    centered = delta - (p * delta).sum()
    return (p * centered.square()).sum().sqrt()


class JointScorer:
    def __init__(self, model):
        from ood_repro.scoring import neutral_point

        head = model.get_output_embeddings()
        self.weight = head.weight.detach().float()
        self.center = neutral_point(self.weight, head.bias)

    def begin(self, cuts):
        self.cuts = set(cuts[:-1])
        self.position = 0
        self.anchor = self.previous = None

    def projection(self, z, logits, p):
        r = z - self.center
        top = logits.topk(2).indices
        n = self.weight[top[0]] - self.weight[top[1]]
        r, n = r / r.norm().clamp_min(1e-30), n / n.norm().clamp_min(1e-30)
        a = (r @ n).clamp(-1., 1.)
        response = self.weight @ torch.stack((r, n), dim=1)
        response = response - (p[:, None] * response).sum(0)
        A, B = (p[:, None] * response.square()).sum(0)
        u, v = response.unbind(1)
        C = (p * u * v).sum()
        orth = (p * (u - a * v).square()).sum().sqrt() / (1 - a.square()).clamp_min(1e-12).sqrt()
        valid = (A > VAR_FLOOR) & (B > VAR_FLOOR)
        rho = (1 - C.square() / (A * B).clamp_min(VAR_FLOOR**2)).clamp(0., 1.)
        return dict(A=A, B=B, C=C, radial=A.sqrt(), orthogonal=orth,
                    orth_valid=(1 - a.square() > 1e-8).float(), rho=rho,
                    schur_valid=valid.float(), ratio=(A / B.clamp_min(VAR_FLOOR)).sqrt())

    @torch.no_grad()
    def score(self, z, logits, _token):
        z, logits = z.float(), logits.float()
        p = logits.softmax(-1)
        out = self.projection(z, logits, p)
        if self.position in self.cuts:
            self.anchor = (z.clone(), logits.clone(), p.clone())
            out.update({key: logits.new_zeros(()) for key in
                        ("anchor_step", "anchor_net", "euclidean_step", "euclidean_net", "local_step")})
        else:
            start_z, start_logits, start_p = self.anchor
            prev_z, prev_logits, prev_p = self.previous
            delta = logits - prev_logits
            out.update(anchor_step=weighted_norm(start_p, delta),
                       anchor_net=weighted_norm(start_p, logits-start_logits),
                       euclidean_step=(z-prev_z).norm(), euclidean_net=(z-start_z).norm(),
                       local_step=weighted_norm(prev_p, delta))
        self.previous = (z.clone(), logits.clone(), p.clone())
        self.position += 1
        return out


def pool(values, valid):
    n = len(values)
    result = {"mean": float(values[valid].mean()) if valid.any() else None}
    sums = np.r_[0., np.cumsum(np.where(valid, values, 0.), dtype=float)]
    counts = np.r_[0, np.cumsum(valid)]
    for label, width in (("w64", min(n, 64)), ("p15", max(1, int(np.ceil(.15*n))))):
        totals = sums[width:] - sums[:-width]
        count = counts[width:] - counts[:-width]
        keep = count >= .8*width
        result[label] = float((totals[keep]/count[keep]).max()) if keep.any() else None
    return result


def summarize(trace, cuts):
    arrays = {k: np.asarray([t["scores"][k] for t in trace]) for k in trace[0]["scores"]}
    if not all(np.isfinite(v).all() for v in arrays.values()):
        raise ValueError("Nonfinite Fisher or path statistic")
    masks = {"rho": arrays["schur_valid"].astype(bool), "ratio": arrays["B"] > VAR_FLOOR,
             "orthogonal": arrays["orth_valid"].astype(bool)}
    projection = {name: pool(arrays[name], masks.get(name, np.ones(len(trace), dtype=bool)))
                  for name in ("rho", "radial", "orthogonal", "ratio")}
    segments = []
    for start, end in zip(cuts, cuts[1:]):
        if end-start < 3:
            continue
        data = {"n": end-start, "local_step": float(arrays["local_step"][start+1:end].mean())}
        for name, field in (("fisher", "anchor"), ("euclidean", "euclidean")):
            arc = float(arrays[f"{field}_step"][start+1:end].sum())
            net = float(arrays[f"{field}_net"][end-1])
            data[name+"_arc"], data[name+"_net"] = arc, net
            # Triangle inequality applies because both terms use the same seminorm.
            data[name] = max(1., arc/net) if net > max(NET_FLOOR, NET_RELATIVE_FLOOR*arc) else None
        segments.append(data)
    columns = ("A", "B", "C", "radial", "orthogonal", "orth_valid", "rho", "schur_valid")
    return projection, segments, {"columns": list(columns), "values": np.column_stack(
        [arrays[k] for k in columns]).tolist()}


def collect(args):
    from tqdm import tqdm
    from ood_repro.cli import environment, load_model
    from ood_repro.engine import eos_ids, replay

    source, output = independent_output(args.source, args.output)
    parent = read(source / "manifest.json")
    cfg = parent["settings"]
    checkpoint = (args.model or Path(cfg["model"])).resolve()
    if (not parent["complete"] or cfg["sample"]["task"] != "math"
            or file_hash(checkpoint/"config.json") != cfg["model_config"]):
        raise ValueError("Use the completed MATH experiment and its original checkpoint")
    if read(checkpoint/"config.json")["model_type"] != "qwen3":
        raise ValueError("This experiment expects the Qwen3 checkpoint")
    paths = sorted((source/"rows").glob("*.json"))
    if len(paths) != parent["count"]:
        raise ValueError("Incomplete source")
    plan = dict(source=parent["signature"], model=str(checkpoint), limit=args.limit, chunk=args.chunk,
                code=file_hash(__file__), variance_floor=VAR_FLOOR, net_floor=NET_FLOOR,
                net_relative_floor=NET_RELATIVE_FLOOR)
    marker = output/"manifest.json"
    old = read(marker) if marker.exists() else None
    if old and old["settings"] != plan:
        raise ValueError("Replay configuration changed; use a new output directory")
    if old and old["complete"]:
        for _ in verified_rows(output, old):
            pass
        return
    if not old and output.exists() and any(output.iterdir()):
        raise ValueError("Nonempty output without manifest")
    model, tokenizer = load_model(SimpleNamespace(model=str(checkpoint), dtype=cfg["dtype"],
        attention="sdpa", device="cuda", model_revision="main", tokenizer_revision=None,
        local_files_only=True, seed=42))
    env = environment(model, tokenizer)
    for key in ("model_commit", "tokenizer_commit", "chat_template_hash"):
        if env[key] != parent["environment"][key]:
            raise ValueError(f"Original model/tokenizer mismatch: {key}")
    if old and any(old["environment"][k] != env[k] for k in ("packages", "cuda", "gpu")):
        raise ValueError("Resume with the same software versions and GPU model")
    (output/"rows").mkdir(parents=True, exist_ok=True)
    manifest = dict(settings=plan, complete=False, environment=env)
    write(marker, manifest)
    scorer = JointScorer(model)
    stops = eos_ids(model, tokenizer)
    done = 0
    for path in tqdm(paths, desc="Scanning MATH / replaying held-out trajectories"):
        row = read(path)
        saved = row["token_scores"]
        if row["split"] != "test" or row["error"] is None or not saved:
            continue
        check_record(row)
        destination = output/"rows"/path.name
        if destination.exists():
            stored = read(destination)
            check_record(stored)
            if stored["source_hash"] != row["record_hash"]:
                raise ValueError(f"Changed source row: {row['id']}")
        else:
            ids = [t["token_id"] for t in saved]
            expected = [(i, t) for i, t in enumerate(row["generated_token_ids"][:len(ids)])]
            if [(t["position"], t["token_id"]) for t in saved] != expected:
                raise ValueError(f"Stored tokens are not a contiguous prefix: {row['id']}")
            cuts, alignment = paragraph_cuts(tokenizer, ids)
            scorer.begin(cuts)
            trace = replay(model, row["prompt_token_ids"], row["generated_token_ids"], scorer,
                           stop_ids=stops, chunk_size=args.chunk, save_tokens=True)["token_scores"]
            if [(t["position"], t["token_id"]) for t in trace] != expected:
                raise ValueError(f"Replay alignment mismatch: {row['id']}")
            projection, segments, tokens = summarize(trace, cuts)
            ref = np.asarray([t["scores"]["fisher_radial"] for t in saved])
            replay_radial = np.asarray([t["scores"]["radial"] for t in trace])
            write(destination, seal_record(dict(id=row["id"], error=row["error"],
                source_hash=row["record_hash"], n_tokens=len(ids), alignment=alignment,
                clean=bool(row["parsed_answer"] is not None and row["stop_reason"] != "max_new_tokens"),
                projection=projection, segments=segments, tokens=tokens,
                reference_mean=float(ref.mean()), radial_mae=float(np.abs(ref-replay_radial).mean()))))
        done += 1
        if done == args.limit:
            break
    if not done or (args.limit and done != args.limit):
        raise ValueError(f"Insufficient eligible rows: {done}")
    manifest["count"] = done
    for _ in verified_rows(output, manifest):
        pass
    write(marker, dict(manifest, complete=True))


def evaluate(labels, scores, pairs, draws):
    from sklearn.metrics import average_precision_score, roc_auc_score

    methods = {"auroc": roc_auc_score, "ap": average_precision_score}
    report = {}
    for name, values in scores.items():
        valid = np.isfinite(values)
        sub = labels[valid]
        report[name] = dict(n=int(valid.sum()), errors=int(sub.sum()))
        if np.unique(sub).size == 2:
            report[name].update({k: float(f(sub, values[valid])) for k, f in methods.items()})
    paired = {}
    for name, baseline in pairs:
        a, b = scores[name], scores[baseline]
        valid = np.isfinite(a) & np.isfinite(b)
        y, a, b = labels[valid], a[valid], b[valid]
        if np.unique(y).size != 2:
            continue
        rng = np.random.default_rng(42)
        classes = [np.flatnonzero(y == v) for v in (False, True)]
        draws_idx = [np.concatenate([rng.choice(g, len(g), replace=True) for g in classes])
                     for _ in range(draws)]
        result = dict(n=len(y), errors=int(y.sum()))
        for metric, f in methods.items():
            delta = [f(y[ix], a[ix])-f(y[ix], b[ix]) for ix in draws_idx]
            result[metric] = dict(delta=float(f(y,a)-f(y,b)),
                                  ci95=np.quantile(delta, [.025,.975]).tolist())
        paired[f"{name} vs {baseline}"] = result
    return dict(metrics=report, paired=paired)


def path_scores(segments):
    result = {}
    for lo, hi, label in ((3, float("inf"), "all"), (3,16,"3_15"), (16,64,"16_63"), (64,float("inf"),"64plus")):
        # Common segment support across all path methods.
        selected = [s for s in segments if lo <= s["n"] < hi
                    and s["fisher"] is not None and s["euclidean"] is not None]
        for key in ("fisher", "euclidean", "local_step"):
            for agg, fn in (("mean", np.mean), ("max", np.max)):
                result[f"{key}/{label}/{agg}"] = float(fn([s[key] for s in selected])) if selected else None
    return result


def analyze(args):
    manifest = read(args.output/"manifest.json")
    if not manifest["complete"]:
        raise ValueError("Replay incomplete")
    coverage, segment_counts, data = Counter(), Counter(), []
    for row in verified_rows(args.output, manifest):
        token_data = row.pop("tokens")
        values = np.asarray(token_data["values"])
        channels = {k:i for i,k in enumerate(token_data["columns"])}
        coverage.update(tokens=len(values), A_near_zero=int((values[:,channels["A"]] <= VAR_FLOOR).sum()),
                        B_near_zero=int((values[:,channels["B"]] <= VAR_FLOOR).sum()),
                        schur_valid=int(values[:,channels["schur_valid"]].sum()),
                        orth_valid=int(values[:,channels["orth_valid"]].sum()))
        segments = row.pop("segments")
        segment_counts.update(eligible_segments=len(segments),
                              fisher_net_near_zero=sum(s["fisher"] is None for s in segments),
                              euclidean_net_near_zero=sum(s["euclidean"] is None for s in segments),
                              common_valid=sum(s["fisher"] is not None and s["euclidean"] is not None
                                               for s in segments))
        projection = {f"{k}/{view}": val for k,p in row.pop("projection").items() for view,val in p.items()}
        data.append(dict(**row, projection=projection, paths=path_scores(segments)))
    y = np.array([r["error"] for r in data], dtype=bool)
    clean = np.array([r["clean"] for r in data])
    lengths = np.array([r["n_tokens"] for r in data])
    audit = dict(mae=float(np.mean([r["radial_mae"] for r in data])),
                 reference_mean=float(np.mean([r["reference_mean"] for r in data])))
    if audit["mae"] > .25*max(audit["reference_mean"], 1e-8):
        raise ValueError(f"Large difference from cached radial scores: {audit}")
    meta = dict(n=len(y), errors=int(y.sum()), audit=audit, settings=manifest["settings"])
    coverage["schur_invalid"] = coverage["tokens"] - coverage["schur_valid"]
    projection_pairs = [(f"{k}/{view}", f"radial/{view}") for k in ("rho","ratio","orthogonal")
                        for view in ("mean","w64","p15")]
    path_pairs = [(f"fisher/{group}/{view}", f"{k}/{group}/{view}") for group in ("all","3_15","16_63","64plus")
                  for view in ("mean","max") for k in ("euclidean","local_step")]
    path_pairs += [(f"fisher/all/{view}", "length_on_path_support") for view in ("mean","max")]
    for family, filename, counts, pairs in (
            ("projection", "projection_report.json", coverage, projection_pairs),
            ("paths", "path_report.json", segment_counts, path_pairs)):
        report = dict(**meta, coverage=dict(counts))
        total_key = "tokens" if family == "projection" else "eligible_segments"
        total = counts[total_key]
        report["coverage_fraction"] = {k: v/total for k,v in counts.items()
                                       if k != total_key} if total else {}
        if not args.audit_only:
            values = {k:np.array([r[family][k] for r in data], dtype=float) for k in data[0][family]}
            values["length"] = lengths
            if family == "paths":
                values["length_on_path_support"] = np.where(np.isfinite(values["fisher/all/mean"]), lengths, np.nan)
            report["all"] = evaluate(y, values, pairs, args.bootstrap)
            report["clean"] = evaluate(y[clean], {k:v[clean] for k,v in values.items()}, pairs, args.bootstrap)
            report["length_strata"] = {}
            for lo, hi in ((0,256),(256,512),(512,1024),(1024,float("inf"))):
                mask = (lengths >= lo) & (lengths < hi)
                report["length_strata"][str(lo)] = evaluate(
                    y[mask], {k:v[mask] for k,v in values.items()}, [], args.bootstrap)
        write(args.output/filename, report)
        print(f"Wrote {filename}: {len(y)} questions / {y.sum()} errors | {audit}", flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    phases = cli.add_subparsers(dest="phase", required=True)
    replay = phases.add_parser("replay")
    replay.add_argument("--source", type=Path, required=True)
    replay.add_argument("--model", type=Path)
    replay.add_argument("--limit", type=int)
    replay.add_argument("--chunk", type=int, default=64)
    evaluation = phases.add_parser("analyze")
    evaluation.add_argument("--bootstrap", type=int, default=1000)
    evaluation.add_argument("--audit-only", action="store_true")
    for phase in (replay,evaluation):
        phase.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    if args.phase == "replay":
        if args.chunk < 1 or (args.limit is not None and args.limit < 1):
            cli.error("Chunk and limit must be positive")
        collect(args)
    else:
        if args.bootstrap < 1:
            cli.error("Bootstrap must be positive")
        analyze(args)


if __name__ == "__main__":
    main()
