"""Frozen, label-blind sampling from existing full-math-fisher-v1 trajectories."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path

from tqdm import tqdm

from geom_diagnostics.run import read, write
from ood_repro.data import digest
from ood_repro.study_io import independent_output, seal_record, check_record


def difficulty(row):
    return str(next((row[k] for k in ("level", "difficulty") if row.get(k) is not None), "unknown"))


def stratified(rows, count, seed):
    """Proportional allocation by level with largest remainders; no error labels."""
    if not 0 < count <= len(rows):
        raise ValueError(f"Requested {count}, only {len(rows)} eligible questions")
    groups = defaultdict(list)
    for row in rows:
        groups[row["level"]].append(row)
    n = len(rows)
    quota = {k: count * len(g) // n for k, g in groups.items()}
    order = sorted(groups, key=lambda k: (-(count * len(groups[k]) % n), k))
    for k in order[: count - sum(quota.values())]:
        quota[k] += 1
    key = lambda r: digest([seed, r["question_hash"], r["id"]])
    return sorted([r for k, g in groups.items() for r in sorted(g, key=key)[: quota[k]]], key=key)


def plan(source, output, phase, count, seed, model_type, task):
    source, output = independent_output(source, output)
    manifest = read(source / "manifest.json")
    cfg = manifest["settings"]
    if (
        not manifest["complete"]
        or manifest["signature"] != digest(cfg)
        or cfg["sample"]["task"] != task
        or manifest["count"] != cfg["sample"]["n"]
    ):
        raise ValueError("Expected a complete full-math-fisher-v1 run (not smoke)")
    split = "test" if phase == "test" else "fit"
    settings = dict(
        parent=manifest["signature"],
        phase=phase,
        seed=seed,
        split=split,
        count=count,
        task=task,
        model_type=model_type,
    )
    excluded = {}
    if phase == "remaining":
        pilot = read(output.parent / "pilot" / "selection.json")
        check_record(pilot)
        if pilot["settings"]["phase"] != "pilot" or any(
            pilot["settings"][k] != settings[k]
            for k in ("parent", "seed", "split", "model_type", "task")
        ):
            raise ValueError("Pilot and remaining fit questions must use the same source and seed")
        settings["pilot"] = pilot["record_hash"]
        excluded = {r["key"]: r["source_hash"] for r in pilot["rows"]}
    marker = output / "selection.json"
    if marker.exists():
        obj = read(marker)
        check_record(obj)
        if obj["settings"] != settings:
            raise ValueError("Selection changed. Use another output root.")
        return obj
    if output.exists() and any(output.iterdir()):
        raise ValueError("Nonempty output lacks selection.json")
    paths = sorted((source / "rows").glob("*.json"))
    if len(paths) != manifest["count"]:
        raise ValueError("Incomplete source rows")
    pool, seen = [], {}
    for path in tqdm(paths, desc="Checking original splits", mininterval=5):
        row = read(path)
        q = row["question_hash"]
        if path.stem != digest(row["id"]) or seen.setdefault(q, row["split"]) != row["split"]:
            raise ValueError(f"Invalid ID or split leakage: {path.name}")
        if row["split"] != split or row["error"] is None or not row["token_scores"]:
            continue
        pool.append(
            dict(
                id=row["id"],
                question_hash=q,
                key=path.stem,
                source_hash=row["record_hash"],
                n=len(row["token_scores"]),
                level=difficulty(row),
            )
        )
    available = len(pool)
    if phase == "remaining":
        found = {r["key"]: r["source_hash"] for r in pool if r["key"] in excluded}
        if found != excluded:
            raise ValueError("Pilot is not a subset of these eligible fit rows")
        pool = [r for r in pool if r["key"] not in excluded]
    selected = stratified(pool, len(pool) if count is None else count, seed) if pool else []
    if not selected and phase != "remaining":
        raise ValueError("No eligible questions")
    extra = {"eligible_fit": available} if phase == "remaining" else {}
    obj = seal_record(
        dict(
            settings=settings,
            eligible=len(pool),
            rows=selected,
            **extra,
            levels=dict(Counter(r["level"] for r in selected)),
            tokens=sum(r["n"] for r in selected),
        )
    )
    output.mkdir(parents=True, exist_ok=True)
    write(marker, obj)
    return obj


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["plan", "replay"])
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--task", choices=["math", "omni"], default="math")
    parser.add_argument("--arch", choices=["qwen3", "qwen2"], default="qwen3")
    parser.add_argument("--phase", choices=["smoke", "pilot", "test", "remaining"], default="pilot")
    parser.add_argument("--count", type=int)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--chunk", type=int, default=64)
    parser.add_argument("--random-seeds", type=int, default=5)
    parser.add_argument("--save-hidden", action="store_true")
    args = parser.parse_args()
    if args.phase in ("test", "remaining") and args.count is not None:
        parser.error("Cannot subsample test or remaining")
    if args.count is None:
        args.count = {"smoke": 12, "pilot": 600, "test": None, "remaining": None}[args.phase]
    if min(args.chunk, args.random_seeds, args.seed + 1) < 1:
        parser.error("Use positive chunk, random-seeds and a nonnegative seed")
    selection = plan(args.source, args.output, args.phase, args.count, args.seed, args.arch, args.task)
    print(
        f'{args.phase} split={selection["settings"]["split"]}, n={len(selection["rows"])}, '
        f'tokens={selection["tokens"]}, levels={selection["levels"]} -> {args.output}',
        flush=True,
    )
    if args.action == "replay" and selection["rows"]:
        from .subspace_replay import run

        run(args, selection)


if __name__ == "__main__":
    main()
