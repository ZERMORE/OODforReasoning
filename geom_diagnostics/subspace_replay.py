"""One batched teacher-forced pass, restartable per question."""
import re
import shutil
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import torch
from tqdm import tqdm

from ood_repro import cli, engine
from ood_repro.study_io import file_hash, check_record, seal_record
from step_ood.token_alignment import original_token_offsets
from . import subspace_geometry as geo
from .run import read, write
from .subspace_plan import difficulty


def save_arrays(path, arrays):
    tmp = path.with_suffix(".npz.tmp")
    with tmp.open("wb") as stream:
        np.savez(stream, **arrays)
    tmp.replace(path)


def layout(tokenizer, ids):
    text, offsets, alignment = original_token_offsets(tokenizer, ids)
    cuts, kinds = [0], []
    for i, (a, b) in enumerate(offsets):
        token = text[a:b].strip()
        if "\n" in text[a:b]:
            cuts.append(i + 1)
        kind = (
            "number"
            if any(c.isdigit() for c in token)
            else "operator"
            if re.fullmatch(r"[=+*/^<>−×÷-]+|\\(times|div|frac|sqrt|cdot)", token)
            else "text"
            if any(c.isalpha() for c in token)
            else "format"
        )
        kinds.append(kind)
    return np.unique(cuts + [len(ids)]), np.asarray(kinds), alignment["method"]


@torch.inference_mode()
def replay(model, prompt, tokens, scorer, chunk):
    """Use the same prefill and next-token positions as engine.replay(chunked)."""
    if not prompt or not tokens:
        raise ValueError("Need prompt and answer tokens")
    device = model.get_input_embeddings().weight.device
    cache = engine.new_cache()
    prev = None
    chunks, states = [], []
    with engine.head_inputs(model) as hook:
        for is_prefill, seq in [(True, prompt[:-1]), (False, [prompt[-1]] + tokens[:-1])]:
            for i in range(0, len(seq), chunk):
                ids = torch.tensor([seq[i : i + chunk]], device=device)
                out = model(input_ids=ids, past_key_values=cache, use_cache=True, return_dict=True)
                cache = out.past_key_values
                if not is_prefill:
                    z, raw = hook["z"][0], out.logits[0]
                    if len(z) != ids.shape[1] or len(raw) != len(z):
                        raise ValueError("LM head must score all positions")
                    states.append(z.clone())
                    if prev is not None:
                        z, raw = torch.cat((prev[0], z)), torch.cat((prev[1], raw))
                    chunks.append(scorer.score(z, raw, prev is None))
                    prev = (z[-1:].clone(), raw[-1:].clone())
                    del z, raw
                hook.clear()
                del out
    trace = {key: np.concatenate([c[key] for c in chunks]) for key in chunks[0]}
    if any(len(v) != len(tokens) or np.isinf(v).any() for v in trace.values()):
        raise ValueError("Invalid trace length or infinite score")
    if not all(np.isfinite(trace[k]).all() for k in ("radial", "shannon", "norm")):
        raise ValueError("Invalid baseline values")
    return torch.cat(states).float(), trace


def aligned(row, stops):
    tokens = row["generated_token_ids"]
    if tokens and tokens[-1] in stops:
        tokens = tokens[:-1]
    saved = row["token_scores"]
    if (
        not tokens
        or any(t in stops for t in tokens)
        or [(t["position"], t["token_id"]) for t in saved] != list(enumerate(tokens))
    ):
        raise ValueError(f"Token alignment mismatch: {row['id']}")
    return tokens


def process(row, model, tokenizer, scorer, stops, args):
    tokens = aligned(row, stops)
    cuts, kinds, alignment = layout(tokenizer, tokens)
    z, trace = replay(model, row["prompt_token_ids"], tokens, scorer, args.chunk)
    states = z.cpu().numpy()
    coords = {name: (z @ b).cpu().numpy() for name, (b, _) in scorer.spaces.items()}
    coords["full"] = states
    scores, probes = geo.trajectory(states, coords, trace, cuts, args.seed)
    cached = np.asarray([s["scores"]["fisher_radial"] for s in row["token_scores"]])
    audit = dict(
        n=len(tokens),
        alignment=alignment,
        n_segments=len(cuts) - 1,
        radial_mae=float(np.abs(cached - trace["radial"]).mean()),
        zero_steps=int(np.sum(trace["bottom.step"] <= geo.EPS)),
        zero_norms=int(np.sum(np.linalg.norm(coords["bottom"], axis=1) <= geo.EPS)),
    )
    diagnostics = {}
    for kind in ["all", "number", "operator", "text", "format"]:
        mask = np.ones(len(tokens), bool) if kind == "all" else kinds == kind
        if mask.any():
            diagnostics[kind] = {"n": int(mask.sum())}
            for name in scorer.spaces:
                for field in ("same", "gap_abs", "kl", "logit_energy", "z_energy"):
                    k = name + "." + field
                    diagnostics[kind][k] = float(trace[k][mask].mean())
    trace.update({"probe_" + name: x for name, x in probes.items()})
    trace.update(
        token_ids=np.asarray(tokens),
        positions=np.arange(len(tokens)),
        cuts=cuts,
        kinds=kinds,
        cached_radial=cached.astype("f"),
    )
    if args.save_hidden:
        # Lossless for BF16 because the array contains the upper 16 bits of FP32.
        trace["hidden_bf16"] = (states.view(np.uint32) >> 16).astype(np.uint16)
    meta = dict(
        id=row["id"],
        question_hash=row["question_hash"],
        source_hash=row["record_hash"],
        level=difficulty(row),
        error=bool(row["error"]),
        parsed=row["parsed_answer"] is not None,
        truncated=row["stop_reason"] == "max_new_tokens",
        scores=scores,
        audit=audit,
        diagnostics=diagnostics,
    )
    return trace, meta


def verify_row(root, entry):
    meta = read(root / (entry["key"] + ".json"))
    check_record(meta)
    if (
        meta["source_hash"] != entry["source_hash"]
        or meta["id"] != entry["id"]
        or meta["arrays_sha"] != file_hash(root / (entry["key"] + ".npz"))
    ):
        raise ValueError(f"Invalid replay row: {entry['id']}")
    return meta


# The previous runner computes identical rows. Only the choice of source split
# for reusing the pilot basis changed. Do not ignore arbitrary implementation changes.
PRE_FULL = "49425e96f1eeb4109392f65c0608300dffc33df7b84393a3a814b1f8728aa6ef"


def compatible_settings(previous, current):
    def normalize(settings):
        code = dict(settings["code"])
        if code.get(Path(__file__).name) == PRE_FULL:
            code[Path(__file__).name] = file_hash(Path(__file__))
        return {**settings, "code": code}

    return normalize(previous) == normalize(current)


def run(args, selection):
    root = args.output
    parent = read(args.source / "manifest.json")
    cfg = parent["settings"]
    checkpoint = (args.model or Path(cfg["model"])).resolve()
    if (
        file_hash(checkpoint / "config.json") != cfg["model_config"]
        or read(checkpoint / "config.json")["model_type"] != args.arch
    ):
        raise ValueError("Expected the original model and architecture")
    paths = [Path(__file__), Path(geo.__file__), Path(engine.__file__)]
    settings = dict(
        selection=selection["record_hash"],
        model=str(checkpoint),
        chunk=args.chunk,
        seeds=args.random_seeds,
        save_hidden=args.save_hidden,
        code={p.name: file_hash(p) for p in paths},
    )
    marker = root / "manifest.json"
    old = read(marker) if marker.exists() else None
    if old and not compatible_settings(old["settings"], settings):
        raise ValueError("Replay settings changed. Use another output root.")
    dest = root / "rows"
    dest.mkdir(exist_ok=True)
    pending = []
    for entry in selection["rows"]:
        if (dest / (entry["key"] + ".json")).exists():
            if not old:
                raise ValueError("Row without manifest")
            verify_row(dest, entry)
        else:
            pending.append(entry)
    if old and old["complete"] and not pending:
        print(f"All rows verified: {root}")
        return
    print(f"Resume: {len(pending)} pending of {len(selection['rows'])}", flush=True)
    reference = None
    if args.phase in ("test", "remaining"):
        pilot = root.parent / "pilot"
        if not (pilot / "manifest.json").exists():
            raise ValueError("Run pilot for this model and dataset first for calibration")
        ref = read(pilot / "manifest.json")
        ref_sel = read(pilot / "selection.json")
        check_record(ref_sel)
        if (
            not ref["complete"]
            or ref["settings"]["selection"] != ref_sel["record_hash"]
            or not compatible_settings(
                {**ref["settings"], "selection": settings["selection"]}, settings
            )
            or any(ref_sel["settings"][k] != selection["settings"][k] for k in ("parent", "seed"))
            or file_hash(pilot / "basis.npz") != ref["basis_sha"]
        ):
            raise ValueError("Complete matching pilot is required")
        reference = pilot / "basis.npz"
    model, tokenizer = cli.load_model(
        SimpleNamespace(
            model=str(checkpoint),
            dtype=cfg["dtype"],
            attention="sdpa",
            device="cuda",
            model_revision="main",
            tokenizer_revision=None,
            local_files_only=True,
            seed=args.seed,
        )
    )
    env = cli.environment(model, tokenizer)
    for key in ("model_commit", "tokenizer_commit", "chat_template_hash"):
        if env[key] != parent["environment"][key]:
            raise ValueError(f"Source model/tokenizer mismatch: {key}")
    if old and any(old["environment"][k] != env[k] for k in ("packages", "cuda", "gpu")):
        raise ValueError("Resume environment changed")
    head = model.get_output_embeddings()
    if head.bias is not None or cfg["dtype"] != "bfloat16":
        raise ValueError("Requires a bias-free BF16 Qwen head")
    basis = root / "basis.npz"
    if old:
        if file_hash(basis) != old["basis_sha"]:
            raise ValueError("SVD cache checksum mismatch")
    elif reference is not None:
        shutil.copyfile(reference, basis)
    else:
        print("Computing FP64 W.T @ W and its eigendecomposition", flush=True)
        save_arrays(basis, geo.decompose(head.weight))
    with np.load(basis) as svd:
        v = svd["v"]
        sigma = svd["sigma"]
        m = round(len(sigma) * 0.05)
        spectrum = dict(
            d=len(sigma),
            m=m,
            residual=float(svd["residual"]),
            orth_error=float(svd["orth_error"]),
            min_sigma=float(sigma[0]),
            cutoff=float(sigma[m - 1]),
            tail_energy=float((sigma[:m] ** 2).sum() / (sigma**2).sum()),
        )
    print("SVD:", spectrum, flush=True)
    manifest = dict(
        settings=settings,
        basis_sha=file_hash(basis),
        spectrum=spectrum,
        environment=env,
        complete=False,
        count=len(selection["rows"]),
    )
    write(marker, manifest)
    scorer = geo.Geometry(head.weight, v, args.random_seeds, args.seed)
    stops = engine.eos_ids(model, tokenizer)
    for index, entry in enumerate(tqdm(pending, desc="FisherSubspace", mininterval=2)):
        key = entry["key"]
        row = read(args.source / "rows" / (key + ".json"))
        check_record(row)
        if (
            row["record_hash"] != entry["source_hash"]
            or row["split"] != selection["settings"]["split"]
        ):
            raise ValueError("Source row has changed")
        if not index:
            engine.check_head(model, row["prompt_token_ids"][: args.chunk])
        torch.cuda.reset_peak_memory_stats()
        start = perf_counter()
        arrays, meta = process(row, model, tokenizer, scorer, stops, args)
        meta["audit"].update(
            seconds=perf_counter() - start, peak_gib=torch.cuda.max_memory_allocated() / 2**30
        )
        path = dest / (key + ".npz")
        save_arrays(path, arrays)
        write(dest / (key + ".json"), seal_record(dict(meta, arrays_sha=file_hash(path))))
    write(marker, dict(manifest, complete=True))
    print(f"Complete: {root}", flush=True)
