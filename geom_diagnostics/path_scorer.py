"""One-pass geometry of adjacent next-token distributions."""
import torch


def path_lengths(previous_z, previous_logits, z, logits):
    before = previous_logits.float().log_softmax(dim=-1)
    after = logits.float().log_softmax(dim=-1)
    p = before.exp()
    diff = logits.float() - previous_logits.float()
    centered = diff - (p*diff).sum()
    length = (p*centered.square()).sum().sqrt()
    # Hellinger chord is numerically stable for near-identical distributions.
    chord = (before.mul(.5).exp() - after.mul(.5).exp()).norm()
    rao = 4*torch.asin((.5*chord).clamp(0,1))
    return (z.float()-previous_z.float()).norm(), length, rao


class PathScorer:
    keys = ("euclidean_step", "fisher_step", "fisher_rao_step")

    def __init__(self, scorer):
        self.scorer = scorer
        self.previous = None
        self.previous_winner = None

    def score(self,z,logits,token):
        out = self.scorer.score(z,logits,token) if self.scorer else {}
        values = path_lengths(*self.previous,z,logits) if self.previous else (logits.new_zeros((),dtype=torch.float32),)*3
        winner = logits.argmax()
        switched = (winner != self.previous_winner).float() if self.previous_winner is not None else logits.new_zeros((),dtype=torch.float32)
        self.previous_winner = winner
        # Clone slices so a stored vector cannot pin the entire prefill buffer.
        self.previous = z.detach().clone(), logits.detach().clone()
        return dict(out,winner_changed=switched,**dict(zip(self.keys,values)))
