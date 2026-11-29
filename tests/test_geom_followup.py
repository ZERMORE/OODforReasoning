"""Tests for cluster independence controls and Fisher path scoring."""
import numpy as np
import pytest
import torch

from geom_diagnostics.ablation import assess, peaks
from geom_diagnostics.extension_analysis import metrics
from geom_diagnostics.format_study import roles
from geom_diagnostics.path_scorer import PathScorer, path_lengths
from geom_diagnostics.scorer import fisher_std


def test_clusters_merge_through_short_gaps():
    assert peaks(np.array([0., 5., 6., 0., 4., 0., 0., 0., 9.]), 2., 2).tolist() == [4., 7.]


def test_format_labels_use_spans():
    text = "Step 1: Add.\nThe answer is 3."
    labels, steps = roles(text, [(0, 7), (8, 12), (13, len(text))])
    assert labels == ["format", "body", "answer"]
    assert steps == [1]


def test_fisher_path_small_displacement_and_reset():
    z = torch.tensor([1., 0.])
    logits = torch.tensor([1., -.5, 2.])
    scorer = PathScorer(None)
    assert all(v.item() == 0. for v in scorer.score(z, logits, 0).values())
    assert all(v.item() == 0. for v in scorer.score(z, logits, 0).values())
    _, local, exact = path_lengths(z, logits, z + .001, logits + torch.tensor([.001, -.001, .002]))
    assert local.item() == pytest.approx(exact.item(), rel=.003)
    assert all(v.item() == 0. for v in PathScorer(None).score(z, logits, 0).values())


def test_static_logits_do_not_determine_boundary_fisher():
    z = torch.tensor([1., 0.])
    w = torch.tensor([[2., 1.], [1., 0.], [0., 0.]])
    altered = w.clone()
    altered[2, 1] = 4.
    normal = w[0] - w[1]
    normal = (normal / normal.norm())[:, None]
    assert torch.equal(w @ z, altered @ z)
    original = fisher_std(w, w @ z, normal).item()
    counterfactual = fisher_std(altered, altered @ z, normal).item()
    assert original != pytest.approx(counterfactual)

def test_paired_rank_statistics_match_metrics_with_ties():
    labels = [0, 1, 1, 0, 0, 1]
    rows = [{"label": y, "question_hash": str(i // 2)} for i, y in enumerate(labels)]
    scores = {"a": [3, 3, 3, 1, 1, 0], "b": [0, 3, 2, 2, 1, 0]}
    paired = assess(rows, scores, {"a-b": [(1, "a"), (-1, "b")]}, 20)
    a, b = (metrics(labels, scores[k]) for k in ("a", "b"))
    for row in paired:
        key = row["metric"]
        assert row["delta"] == pytest.approx(a[key] - b[key])
        assert row["draws"] == 20
