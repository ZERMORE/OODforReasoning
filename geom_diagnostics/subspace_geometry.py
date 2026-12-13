"""FS01-03. Project the input to the *original* head, never change p for Fisher."""
import math
import numpy as np
import torch

EPS = 1e-10


@torch.no_grad()
def decompose(weight, block=4096):
    """Ascending right singular basis. Accumulate W'W in FP64 without forming U."""
    d = weight.shape[1]
    gram = torch.zeros((d, d), dtype=torch.float64, device=weight.device)
    for rows in weight.split(block):
        w = rows.double()
        gram.addmm_(w.T, w)
    gram = gram.cpu()
    eig, vectors = torch.linalg.eigh(gram)
    scale = eig[-1].item()
    if not scale > 0 or eig[0] < -scale * 1e-10:
        raise ValueError("Invalid output head Gram spectrum")
    residual = ((gram @ vectors - vectors * eig).norm(dim=0).max() / scale).item()
    orth = (vectors.T @ vectors - torch.eye(d)).abs().max().item()
    if not max(orth, residual) < 1e-7:
        raise ValueError("Unreliable right singular vectors")
    return dict(
        v=vectors.float().numpy(),
        sigma=eig.clamp_min(0).sqrt().numpy(),
        residual=np.array(residual),
        orth_error=np.array(orth),
    )


def make_bases(v, seeds, seed):
    d = len(v)
    m = max(1, round(0.05 * d))
    mid = (d - m) // 2
    spaces = {"bottom": v[:, :m], "middle": v[:, mid : mid + m], "top": v[:, -m:]}
    for i in range(seeds):
        rng = torch.Generator().manual_seed(seed + i)
        spaces[f"svd{i}"] = v[:, torch.randperm(d, generator=rng)[:m]]
        spaces[f"random{i}"] = torch.linalg.qr(torch.randn(d, m, generator=rng)).Q
    return spaces


def divide(num, den):
    return torch.where(den > EPS, num / den.clamp_min(EPS), torch.nan)


def weighted_sd(p, logits):
    diff = logits - (p * logits).sum(-1, keepdim=True)
    return (p * diff.square()).sum(-1).sqrt()


class Geometry:
    def __init__(self, weight, vectors, seeds=5, seed=42):
        self.w = weight.detach().float()
        self.spaces = {}
        v = torch.as_tensor(vectors, dtype=torch.float32, device="cpu")
        for name, basis in make_bases(v, seeds, seed).items():
            b = basis.to(self.w.device).contiguous()
            self.spaces[name] = (b, self.w @ b)
        self.extra = {
            f"{side}{pct}": (v[:, :k] if side == "bottom" else v[:, -k:]).to(self.w.device)
            for pct, k in [
                (1, max(1, round(0.01 * len(v)))),
                (10, round(0.10 * len(v))),
                (256, min(len(v), 256)),
            ]
            for side in ("bottom", "top")
            if side == "bottom" or pct != 256
        }
        self.extra = {key: (b, self.w @ b) for key, b in self.extra.items()}

    @torch.no_grad()
    def score(self, states, raw_logits, first):
        """Includes previous state as first row on later chunks. Edges end at row t."""
        z, logits = states.float(), raw_logits.float()
        p = logits.softmax(-1)
        top, ids = logits.topk(min(20, logits.shape[-1]), dim=-1)
        pair = ids[:, :2]
        lq = top.log_softmax(-1)
        norm = z.norm(dim=-1)
        wz = z @ self.w.T
        normal = self.w[pair[:, 0]] - self.w[pair[:, 1]]
        normal = torch.nn.functional.normalize(normal, dim=-1)
        orth = z - (normal * z).sum(-1, keepdim=True) * normal
        out = dict(
            radial=divide(weighted_sd(p, wz), norm),
            orthogonal=divide(weighted_sd(p, orth @ self.w.T), orth.norm(dim=-1)),
            sqrt_varentropy=weighted_sd(p, logits),
            shannon=(lq.exp() * lq).sum(-1),
            margin=top[:, 0] - top[:, 1],
            max_p=p.amax(-1),
            norm=norm,
        )
        edge = weighted_sd(p[:-1], logits.diff(dim=0))
        out["full.path"] = torch.cat((z.new_full((1,), torch.nan), edge))
        base = wz.log_softmax(-1)
        base_p = base.exp()
        base_pair = wz.topk(2, dim=-1).indices
        for name, (b, wb) in self.spaces.items():
            r = z @ b
            response = r @ wb.T
            out[name + ".radial"] = divide(weighted_sd(p, response), r.norm(dim=-1))
            path = weighted_sd(p[:-1], response.diff(dim=0))
            out[name + ".path"] = torch.cat((z.new_full((1,), torch.nan), path))
            # Use FP32 reconstructed full logits for both sides of the deletion test.
            removed = wz - response
            out[name + ".same"] = (removed.argmax(-1) == base_pair[:, 0]).float()
            out[name + ".kl"] = (base_p * (base - removed.log_softmax(-1))).sum(-1).clamp_min(0)
            out[name + ".gap_abs"] = response.gather(1, base_pair).diff(dim=1).abs().squeeze(1)
            out[name + ".z_energy"] = divide(r.square().sum(-1), norm.square())
            out[name + ".logit_energy"] = divide(response.square().sum(-1), wz.square().sum(-1))
            if name == "top":
                out["remove_top5"] = divide(weighted_sd(p, removed), (z - r @ b.T).norm(dim=-1))
        for name, (b, wb) in self.extra.items():
            r = z @ b
            response = r @ wb.T
            if name.startswith("top"):
                out["remove_" + name] = divide(
                    weighted_sd(p, wz - response), (z - r @ b.T).norm(dim=-1)
                )
            else:
                out[name + ".radial"] = divide(weighted_sd(p, response), r.norm(dim=-1))
        keys = list(out)
        batch = torch.stack(list(out.values()), dim=0)[:, 0 if first else 1 :].cpu().numpy()
        return dict(zip(keys, batch))


def cosine_change(a, b):
    denom = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
    cosine = np.divide((a * b).sum(1), denom, out=np.full(len(a), np.nan), where=denom > EPS)
    return 1 - np.clip(cosine, -1, 1)


def tortuosity(x, starts, ends):
    """Intervals [start, end), fixed Euclidean metric, no segment-crossing edge."""
    starts, ends = np.asarray(starts), np.asarray(ends)
    cum = np.r_[0.0, np.linalg.norm(np.diff(x, axis=0), axis=1).cumsum(dtype=float)]
    arc = cum[ends - 1] - cum[starts]
    net = np.empty(len(starts))
    for i in range(0, len(starts), 256):
        block = slice(i, i + 256)
        net[block] = np.linalg.norm(x[ends[block] - 1] - x[starts[block]], axis=1)
    valid = (ends - starts >= 3) & (arc > EPS)
    return np.clip(1 - np.divide(net, arc, out=np.full(len(net), np.nan), where=valid), 0, 1)


def motion(coords, full_step):
    step = np.diff(coords, axis=0)
    lengths = np.linalg.norm(step, axis=1)
    portion = np.divide(lengths, full_step, out=np.full(len(lengths), np.nan), where=full_step > EPS)
    return {
        "step": np.r_[np.nan, lengths],
        "angle": np.r_[np.nan, cosine_change(coords[:-1], coords[1:])],
        "turn": np.r_[np.nan, np.nan, cosine_change(step[:-1], step[1:])][: len(coords)],
        "share": np.r_[np.nan, portion**2],
    }


def valid_max(x):
    return float(np.nanmax(x)) if np.isfinite(x).any() else None


def valid_mean(x):
    return float(np.nanmean(x)) if np.isfinite(x).any() else None


def pool(values, cuts, lag=0):
    """An edge uses 2 states and a turn uses 3. Keep all endpoints within each window."""
    n = len(values)
    width = min(n, 64)
    keep = np.isfinite(values)
    sums = np.r_[0.0, np.cumsum(np.where(keep, values, 0.0), dtype=float)]
    counts = np.r_[0, np.cumsum(keep)]

    def averages(start, end):
        left = np.minimum(start + lag, end)
        k = counts[end] - counts[left]
        return np.divide(sums[end] - sums[left], k, out=np.full(len(k), np.nan), where=k > 0)

    windows = np.arange(n - width + 1)
    parts = averages(cuts[:-1], cuts[1:])
    return dict(
        mean=valid_mean(values[lag:]),
        w64=valid_max(averages(windows, windows + width)),
        seg_max=valid_max(parts),
        seg_mean=valid_mean(parts),
    )


def trajectory(states, spaces, signals, cuts, seed):
    """FS03, computed on CPU. Save the main coordinates for reaggregation."""
    from ood_repro.evidence import evidence_drop

    n = len(states)
    cuts = np.asarray(cuts)
    scores = {"length": n, "shannon_drop": evidence_drop(signals["shannon"])[0]}
    if n >= 16:
        scores["radial_block16"] = float(
            signals["radial"][: n // 16 * 16].reshape(-1, 16).mean(1).max()
        )
    full_step = np.linalg.norm(np.diff(states, axis=0), axis=1)
    order = np.arange(n)
    rng = np.random.default_rng(seed)
    for a, b in zip(cuts[:-1], cuts[1:]):
        if b - a > 3:
            rng.shuffle(order[a + 1 : b - 1])
    start = np.arange(max(1, n - 63))
    probes = {}
    for name, x in spaces.items():
        if name == "bottom":
            signals["bottom_coords"] = x
        probes[name] = x.mean(axis=0)
        for k, values in motion(x, full_step).items():
            signals[f"{name}.{k}"] = values
        step = signals[name + ".step"]
        signals[name + ".unit_path"] = np.divide(
            signals[name + ".path"], step, out=np.full(n, np.nan), where=step > EPS
        )
        parts = tortuosity(x, cuts[:-1], cuts[1:])
        shuffled = tortuosity(x[order], cuts[:-1], cuts[1:])
        for k, v in dict(
            whole=valid_mean(tortuosity(x, [0], [n])),
            w64=valid_max(tortuosity(x, start, start + min(n, 64))),
            seg_mean=valid_mean(parts),
            seg_max=valid_max(parts),
            shuffled_seg_mean=valid_mean(shuffled),
        ).items():
            scores[f"{name}.tort/{k}"] = v
    # Transition t -> t+1 stored at t+1, with confidence from the left endpoint.
    q = 1 + signals["shannon"] / math.log(20)
    signals["confidence"] = q
    signals["motion_conf"] = signals["bottom.angle"] * np.r_[np.nan, q[:-1]]
    signals["motion_shift"] = signals["bottom.angle"] * np.r_[np.nan, np.roll(q, n // 2)[:-1]]
    for key, x in signals.items():
        field = key.split(".")[-1]
        if field in {"same", "kl", "gap_abs", "z_energy", "logit_energy", "bottom_coords"}:
            continue
        lag = (
            2
            if field == "turn"
            else int(
                field in {"step", "share", "angle", "path", "unit_path", "motion_conf", "motion_shift"}
            )
        )
        for view, val in pool(x, cuts, lag).items():
            scores[f"{key}/{view}"] = val
    return scores, probes
