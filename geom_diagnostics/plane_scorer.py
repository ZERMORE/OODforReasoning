"""Full-vocabulary Fisher in two-dimensional output-head subspaces."""
import torch

from ood_repro.scoring import neutral_point


def plane_std(p, centered_response, radial, other):
    """Largest Fisher standard deviation over unit vectors in span(radial, other).

    Both directions are unit vectors. Columns of centered_response are their
    centered vocabulary responses under p. Collinear directions reduce to rank one.
    """
    projection = (radial @ other).clamp(-1, 1)
    perpendicular = (other - projection * radial).norm()
    valid = perpendicular > 1e-5
    denom = torch.where(valid, perpendicular, 1.)
    first, second = centered_response.unbind(dim=1)
    second = torch.where(valid, (second - projection * first) / denom, 0.)
    a = p @ first.square()
    b = p @ (first * second)
    c = p @ second.square()
    return ((a + c + torch.hypot(a - c, 2 * b)) / 2).clamp_min(0).sqrt()


class PlaneScorer:
    def __init__(self, model):
        head = model.get_output_embeddings()
        self.weight = head.weight.detach().float()
        self.center = neutral_point(head.weight, head.bias)
        generator = torch.Generator(device="cpu").manual_seed(42)
        random = torch.randn(self.weight.shape[1], generator=generator)
        self.random = (random / random.norm()).to(self.weight.device)
        self.random_response = self.weight @ self.random

    @torch.inference_mode()
    def score(self, z, logits, token):
        logits = logits.float()
        centered = z.float() - self.center
        norm = centered.norm()
        values, ids = logits.topk(2)
        normal = self.weight[ids[0]] - self.weight[ids[1]]
        normal_norm = normal.norm()
        if not bool(torch.isfinite(norm + normal_norm) & (norm > 0) & (normal_norm > 0)):
            raise ValueError("Undefined Fisher-plane directions")
        radial, normal = centered / norm, normal / normal_norm
        p = logits.softmax(-1)
        # Replay logits can originate in BF16. Use FP32 head responses here
        # so the plane and single-direction controls use the same arithmetic.
        responses = torch.column_stack((
            self.weight @ radial, self.weight @ normal, self.random_response,
        ))
        responses -= p @ responses
        radial_std, normal_std = (p @ responses[:, :2].square()).sqrt().unbind()
        return dict(logit_margin=values[0] - values[1], fisher_radial=radial_std,
                    fisher_normal=normal_std, fisher_direction_max=torch.maximum(radial_std, normal_std),
                    fisher_boundary_plane=plane_std(p, responses[:, :2], radial, normal),
                    fisher_random_plane=plane_std(p, responses[:, [0, 2]], radial, self.random))
