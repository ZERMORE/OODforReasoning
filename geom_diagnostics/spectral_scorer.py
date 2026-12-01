"""Batched conditional Top-K output-head Fisher spectrum."""
import torch


@torch.inference_mode()
def spectrum(weight, logits, delta=None, subspace=3):
    """Inputs are [batch,K,d], [batch,K], and optional [batch,d]."""
    q = logits.softmax(dim=-1)
    centered = weight - (q.unsqueeze(-1) * weight).sum(dim=-2, keepdim=True)
    factor = q.sqrt().unsqueeze(-1) * centered
    gram = factor @ factor.transpose(-1, -2)
    if delta is None:
        eigenvalues = torch.linalg.eigvalsh(gram)
    else:
        eigenvalues, left = torch.linalg.eigh(gram)
    eigenvalues = eigenvalues.clamp_min(0)
    largest = eigenvalues[:, -1]
    trace = eigenvalues.sum(dim=-1)
    denom = eigenvalues.square().sum(dim=-1)
    effective = torch.where(denom > 0, trace.square() / denom, 0.)
    result = {
        "lambda_max": largest,
        "sqrt_lambda_max": largest.sqrt(),
        "effective_rank": effective,
        "trace": trace,
        "rank_entropy_control": -(q * q.clamp_min(torch.finfo(q.dtype).tiny).log()).sum(dim=-1),
    }
    if delta is not None:
        response = (factor @ delta.unsqueeze(-1)).squeeze(-1)
        delta_sq = delta.square().sum(dim=-1)
        scale = min(subspace, weight.shape[1] - 1)
        lambdas = eigenvalues[:, -scale:]
        projections = (left[:, :, -scale:].transpose(-1, -2) @ response.unsqueeze(-1)).squeeze(-1)
        keep = lambdas > (largest * 1e-6).unsqueeze(-1)
        # u_i^T delta = (a_i^T B delta) / sqrt(lambda_i), with a_i from BB^T.
        squared = torch.where(keep, projections.square() / torch.where(keep, lambdas, 1.), 0.)
        norm = torch.where(delta_sq > 0, delta_sq, 1.)
        result.update(alignment=(squared.sum(dim=-1) / norm).clamp(0, 1),
                      displacement=delta_sq.sqrt(),
                      path_fisher=response.square().sum(dim=-1).sqrt())
    return result


class SpectralCapture:
    """Capture features on device, then compute small spectra in token batches."""

    def __init__(self, model, ks, batch_size, subspace):
        self.weight = model.get_output_embeddings().weight.detach()
        self.ks, self.batch_size, self.subspace = ks, batch_size, subspace
        if max(ks) > self.weight.shape[0]:
            raise ValueError("K exceeds vocabulary size")
        self.reset()

    def reset(self):
        self.states, self.values, self.ids, self.logz = [], [], [], []

    def score(self, z, logits, token):
        self.states.append(z.float().clone())
        logits = logits.float()
        values, ids = logits.topk(max(self.ks))
        self.values.append(values)
        self.ids.append(ids)
        self.logz.append(logits.logsumexp(dim=-1))
        return {"logit_margin": values[0] - values[1]}

    @torch.inference_mode()
    def finish(self, positions):
        if len(positions) != len(self.states):
            raise ValueError("Captured states and replay positions differ")
        states, values, ids, logz = map(torch.stack, (self.states, self.values, self.ids, self.logz))
        scores = {}
        for start in range(0, len(positions), self.batch_size):
            end = min(start + self.batch_size, len(positions))
            batch = slice(start, end)
            following = states[(torch.arange(start, end, device=states.device)+1).clamp_max(len(positions)-1)]
            delta = following - states[batch]
            weight = self.weight[ids[batch]].float()
            for k in self.ks:
                selected = values[batch, :k]
                result = spectrum(weight[:, :k], selected, delta, self.subspace)
                result["top_mass"] = (selected.logsumexp(dim=-1) - logz[batch]).exp().clamp(max=1.)
                for key, vector in result.items():
                    scores.setdefault(f"k{k}_{key}", []).append(vector)
        names = list(scores)
        matrix = torch.stack([torch.cat(scores[key]) for key in names], dim=1).cpu()
        if not torch.isfinite(matrix).all():
            raise ValueError("Nonfinite spectral scores")
        rows = [dict(zip(names, values)) for values in matrix.tolist()]
        for i, row in enumerate(rows):
            if i+1 >= len(rows) or positions[i+1] != positions[i]+1:
                for key in names:
                    if key.endswith(("_alignment", "_displacement", "_path_fisher")):
                        row.pop(key)
        return rows

