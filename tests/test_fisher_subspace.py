"""CPU tests, including an offline randomly initialized tiny Qwen2."""
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from geom_diagnostics import subspace_geometry as g
from geom_diagnostics.run import write
from geom_diagnostics.subspace_plan import plan, stratified
from geom_diagnostics.subspace_replay import aligned, replay, process, verify_row, save_arrays
from ood_repro.data import digest
from ood_repro.study_io import file_hash, seal_record


def toy():
    torch.manual_seed(3)
    w = torch.randn(53, 40)
    z = torch.randn(17, 40)
    b = g.decompose(w, block=6)
    return w, z, b, g.Geometry(w, b["v"], 2, 42)


def test_spectrum_projection_and_weighted_length():
    w, z, basis, geo = toy()
    np.testing.assert_allclose(basis["sigma"], torch.linalg.svdvals(w.double()).flip(0), atol=1e-9)
    logits = z @ w.T
    out = geo.score(z, logits, True)
    b, _ = geo.spaces["bottom"]
    r = (z @ b) @ b.T
    for t in range(2):
        p = logits[t].double().softmax(0)
        f = torch.diag(p) - torch.outer(p, p)
        G = w.double().T @ f @ w.double()
        for v, name, index in [
            (r[t] / r[t].norm(), "bottom.radial", t),
            (r[t + 1] - r[t], "bottom.path", t + 1),
            (z[t] / z[t].norm(), "radial", t),
        ]:
            exact = (v.double() @ G @ v.double()).sqrt()
            assert out[name][index] == pytest.approx(float(exact), abs=1e-5)
    assert np.isnan(out["bottom.path"][0])
    assert np.max(out["bottom.radial"]) <= basis["sigma"][1] / np.sqrt(2) + 1e-6
    np.testing.assert_allclose(out["radial"] * out["norm"], out["sqrt_varentropy"], atol=1e-5)
    np.testing.assert_allclose(out["bottom.same"], (logits.argmax(1) == ((z - r) @ w.T).argmax(1)))
    assert np.max(out["bottom.kl"]) >= 0


def test_exact_null_space():
    w, z, _, _ = toy()
    w[:, :2] = 0
    geo = g.Geometry(w, np.eye(40), 1)
    out = geo.score(z, z @ w.T, True)
    assert np.max(out["bottom.radial"]) == 0
    assert np.max(out["bottom.path"][1:]) == 0
    assert np.all(out["bottom.same"] == 1)
    assert np.linalg.norm(np.diff(z[:, :2], axis=0)) > 0


def test_paths_and_pooling():
    x = np.array([[0.0, 0.0], [1.0, 0.0], [2.0, 0.0], [1.0, 0.0], [1.0, 0.0], [1.0, 0.0]])
    np.testing.assert_allclose(g.tortuosity(x, [0, 1, 3], [3, 4, 6]), [0, 1, np.nan])
    assert np.isnan(g.motion(x, np.linalg.norm(np.diff(x, axis=0), axis=1))["turn"][-1])
    result = g.pool(np.array([np.nan, 2, 2, 100, 3, 3]), np.array([0, 3, 6]), 1)
    assert result["seg_max"] == 3 and result["mean"] == 22
    y = np.zeros(65)
    y[1] = y[-1] = 63
    assert g.pool(y, np.array([0, 65]), 1)["w64"] == 1
    assert g.pool(np.array([np.nan]), np.array([0, 1]), 1)["mean"] is None


def test_plan_no_test_or_label_selection(tmp_path):
    source, root = tmp_path / "source", tmp_path / "pilot"
    (source / "rows").mkdir(parents=True)
    cfg = dict(sample=dict(task="math", n=40))
    write(source / "manifest.json", dict(settings=cfg, signature=digest(cfg), count=40, complete=True))
    for i in range(40):
        obj = seal_record(
            dict(
                id=i,
                level=i % 2,
                question_hash=str(i),
                split="fit" if i < 30 else "test",
                token_scores=[1],
                error=(None if i == 0 else bool(i % 3)),
            )
        )
        write(source / "rows" / (digest(i) + ".json"), obj)
    args = (source, root, "pilot", 12, 42, "qwen3", "math")
    s = plan(*args)
    assert s == plan(*args)
    assert s["levels"] == {"0": 6, "1": 6}
    assert all(0 < r["id"] < 30 for r in s["rows"])
    assert stratified(s["rows"][::-1], 12, 42) == s["rows"]
    with pytest.raises(ValueError, match="Selection changed"):
        plan(source, root, "test", None, 42, "qwen3", "math")


class Tokenizer:
    def decode(self, ids, **kwargs):
        self.ids = ids
        return "".join("\n" if i % 7 == 4 else str(i % 10) for i in ids)

    def __call__(self, text, **kwargs):
        return {"input_ids": self.ids, "offset_mapping": [(i, i + 1) for i in range(len(text))]}


def test_chunked_qwen_and_resume(tmp_path):
    tr = pytest.importorskip("transformers")
    torch.manual_seed(4)
    model = tr.Qwen2ForCausalLM(
        tr.Qwen2Config(
            vocab_size=67,
            hidden_size=40,
            intermediate_size=56,
            num_attention_heads=4,
            num_key_value_heads=2,
            num_hidden_layers=2,
            max_position_embeddings=512,
        )
    ).eval()
    w = model.get_output_embeddings().weight.detach()
    geo = g.Geometry(w, g.decompose(w)["v"], 1)
    prompt, tokens = [3, 4, 5, 6, 7, 8], list(range(1, 60)) + list(range(1, 14))
    z, values = replay(model, prompt, tokens, geo, 7)
    ref = model(torch.tensor([prompt + tokens[:-1]]), output_hidden_states=True)
    ref_z = ref.hidden_states[-1][0, len(prompt) - 1 :].detach()
    torch.testing.assert_close(z, ref_z)
    direct = geo.score(ref_z, ref.logits[0, len(prompt) - 1 :].detach(), True)
    for k in values:
        np.testing.assert_allclose(values[k], direct[k], atol=3e-6, equal_nan=True, err_msg=k)
    saved = [
        dict(position=i, token_id=t, scores={"fisher_radial": float(values["radial"][i])})
        for i, t in enumerate(tokens)
    ]
    row = dict(
        prompt_token_ids=prompt,
        generated_token_ids=tokens + [66],
        token_scores=saved,
        id="q",
        error=True,
        parsed_answer="2",
        stop_reason="eos",
        question_hash="q",
        record_hash="sig",
    )
    assert aligned(row, {66}) == tokens
    with pytest.raises(ValueError, match="alignment"):
        aligned(row, {3, 66})
    arr, meta = process(
        row, model, Tokenizer(), geo, {66}, SimpleNamespace(chunk=7, seed=42, save_hidden=True)
    )
    assert arr["bottom_coords"].shape == (len(tokens), 2)
    assert meta["audit"]["radial_mae"] < 1e-6
    assert meta["scores"]["bottom.tort/w64"] is not None
    path = tmp_path / "row.npz"
    save_arrays(path, arr)
    write(tmp_path / "row.json", seal_record(dict(meta, arrays_sha=file_hash(path))))
    entry = dict(id="q", source_hash="sig", key="row")
    assert verify_row(tmp_path, entry)["id"] == "q"
    path.write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="Invalid replay"):
        verify_row(tmp_path, entry)


def test_paired_with_ties_matches_sklearn():
    from geom_diagnostics.subspace_analysis import paired, metrics

    rng = np.random.default_rng(17)
    y = rng.integers(0, 2, 256)
    a, b = rng.integers(0, 5, (2, 256))
    res = paired(y, a, b, 100, np.arange(len(y)) // 2)
    for k in ("auroc", "ap"):
        assert res[k]["delta"] == pytest.approx(metrics(y, a)[k] - metrics(y, b)[k])
        assert res[k]["low"] <= res[k]["high"]


def test_pilot_and_test_pipeline(tmp_path, monkeypatch):
    tr = pytest.importorskip("transformers")
    from geom_diagnostics import subspace_replay as runner
    from geom_diagnostics.subspace_analysis import analyze
    from geom_diagnostics.run import read

    torch.manual_seed(91)
    model = tr.Qwen2ForCausalLM(
        tr.Qwen2Config(
            vocab_size=67,
            hidden_size=40,
            intermediate_size=56,
            num_attention_heads=4,
            num_key_value_heads=2,
            num_hidden_layers=1,
            max_position_embeddings=256,
            eos_token_id=66,
        )
    ).eval()
    monkeypatch.setattr(runner.cli, "load_model", lambda _: (model, Tokenizer()))
    env = dict(
        gpu=None,
        packages={},
        cuda=None,
        model_commit=None,
        tokenizer_commit=None,
        chat_template_hash="abc",
    )
    monkeypatch.setattr(runner.cli, "environment", lambda *_: env)
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda: None)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda: 0)
    source = tmp_path / "source"
    (source / "rows").mkdir(parents=True)
    write(source / "config.json", {"model_type": "qwen2"})
    cfg = dict(
        sample=dict(task="math", n=60),
        model=str(source),
        dtype="bfloat16",
        model_config=file_hash(source / "config.json"),
    )
    write(
        source / "manifest.json",
        dict(settings=cfg, signature=digest(cfg), count=60, complete=True, environment=env),
    )
    for i in range(60):
        tokens = list(range(1, 17 + i % 20))
        saved = [
            dict(
                position=j,
                token_id=t,
                scores=dict(
                    fisher_radial=0.1 + i * 0.001,
                    shannon_top20=-0.1 - j * 0.001,
                    nci=0.02 * i,
                    angle_boundary=0.003 * j,
                    fisher_normal=0.2 + i % 3,
                ),
            )
            for j, t in enumerate(tokens)
        ]
        row = seal_record(
            dict(
                id=str(i),
                question_hash=str(i),
                level=i % 3,
                split="fit" if i < 48 else "test",
                error=bool(i % 2),
                prompt_token_ids=[i, 2, 3, 4],
                generated_token_ids=tokens + [66],
                token_scores=saved,
                parsed_answer="1",
                stop_reason="eos",
            )
        )
        write(source / "rows" / (digest(str(i)) + ".json"), row)
    for phase in ("pilot", "test", "remaining"):
        root = tmp_path / phase
        selection = plan(source, root, phase, 36 if phase == "pilot" else None, 42, "qwen2", "math")
        args = SimpleNamespace(
            source=source,
            output=root,
            model=None,
            arch="qwen2",
            phase=phase,
            seed=42,
            chunk=16,
            random_seeds=1,
            save_hidden=False,
        )
        runner.run(args, selection)
        entry = selection["rows"][0]
        path = root / "rows" / (entry["key"] + ".json")
        saved = read(path)
        path.rename(path.with_suffix(".backup"))
        runner.run(args, selection)
        assert read(path)["scores"] == saved["scores"]
        if phase == "remaining":
            continue
        analyze(root, 20)
        report = read(root / "analysis" / "report.json")
        assert report["n"] == (36 if phase == "pilot" else 12)
        assert report["primary"]["probe/bottom"]["auroc"] is not None
        assert report["paired"]["bottom.angle/w64 - full.angle/w64"]["draws"] > 0
        assert (root / "analysis" / "deletion.csv").is_file()
        assert (root / "analysis" / "questions.csv").is_file()

    import csv
    from geom_diagnostics.subspace_cached import evaluate

    analyze(tmp_path, 20, full=True)
    report = read(tmp_path / "full" / "analysis" / "report.json")
    assert report["n"] == 60 and report["errors"] == 30
    assert report["heldout"]["nonpilot"]["n"] == 24
    assert report["heldout"]["original_test"]["n"] == 12
    assert sum(f["n"] for f in report["folds"]) == 60
    assert report["primary"]["learned3"]["n"] == 60
    assert report["primary"]["probe/bottom"]["n"] == 60
    evaluate(source, tmp_path / "cached", 36, 42)
    cached = read(tmp_path / "cached" / "report.json")
    assert cached["protocols"]["full_oof"]["n"] == 60
    assert cached["protocols"]["nonpilot"]["n"] == 24
    for folder in (tmp_path / "full" / "analysis", tmp_path / "cached"):
        with (folder / "questions.csv").open(encoding="utf-8-sig") as f:
            ids = list(csv.DictReader(f))
        assert len(set(r["id"] for r in ids)) == len(ids) == 60


def test_same_fold_label_changes_do_not_reach_its_predictions():
    from geom_diagnostics.subspace_analysis import enrich
    from geom_diagnostics.subspace_cached import fold_of

    rng = np.random.default_rng(11)
    rows = [
        dict(
            question_hash=str(i // 2),
            error=bool(i % 2),
            scores={
                k: float(rng.random())
                for k in ["confidence/mean", "shannon_drop", "radial_block16", "bottom.angle/w64"]
            },
        )
        for i in range(160)
    ]
    features = {"bottom": rng.normal(size=(160, 8))}
    a, _ = enrich(rows, features, 0, full=True)
    mask = np.array([fold_of(r["question_hash"]) == 2 for r in rows])
    for i in np.flatnonzero(mask):
        rows[i]["error"] = True
    b, _ = enrich(rows, features, 0, full=True)
    for k in ("probe/bottom", "learned2", "learned3", "fusion3"):
        assert np.isfinite(a[k][mask]).all()
        np.testing.assert_allclose(a[k][mask], b[k][mask])


def test_long_trace_windows_and_boundaries():
    n = 8192
    x = np.arange(n, dtype=float).reshape(n, 1)
    a = np.arange(n - 63)
    assert np.max(g.tortuosity(x, a, a + 64)) == 0.0
    arr = np.full(n, 0.0)
    arr[61:125] = 1
    assert g.pool(arr, np.array([0, 80, n]))["w64"] == 1.0
    assert g.pool(arr, np.array([0, 80, n]))["seg_max"] == 19 / 80


def test_resume_only_accepts_known_replay_upgrade():
    from geom_diagnostics import subspace_replay as runner

    filename = "subspace_replay.py"
    current = dict(chunk=64, code={filename: file_hash(runner.Path(runner.__file__))})
    prior = dict(chunk=64, code={filename: runner.PRE_FULL})
    assert runner.compatible_settings(prior, prior)
    assert runner.compatible_settings(current, prior)
    assert runner.compatible_settings(prior, current)
    assert not runner.compatible_settings(prior, dict(current, chunk=32))
    assert not runner.compatible_settings(current, dict(prior, code={filename: "unknown"}))
