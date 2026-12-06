"""Growth tests. Run with `python -m pytest tests` or `python tests/test_growth.py`."""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from growlm.checkpoint import load_checkpoint, save_checkpoint  # noqa: E402
from growlm.growth import depth_plan, grow_depth, grow_width, max_output_diff  # noqa: E402
from growlm.model import GrowLM, ModelConfig  # noqa: E402

TOL = 1e-9  # in float64, growth should be exact up to rounding


def trained_like(tie=True, seed=0) -> GrowLM:
    """Small model with every parameter randomized (incl. norm weights), in float64."""
    torch.manual_seed(seed)
    m = GrowLM(ModelConfig(vocab_size=97, d_model=64, n_layers=3, head_dim=16, tie_embeddings=tie)).double()
    with torch.no_grad():
        for p in m.parameters():
            p.add_(torch.randn_like(p) * 0.1)
    return m


def test_depth_plan():
    assert depth_plan(4, 8) == [(0, False), (0, True), (1, False), (1, True), (2, False), (2, True), (3, False), (3, True)]
    plan = depth_plan(3, 10)
    assert len(plan) == 10 and [s for s, c in plan if not c] == [0, 1, 2]


def test_grow_depth_preserves_outputs():
    for tie in (True, False):
        m = trained_like(tie)
        g = grow_depth(m, 7)
        assert g.cfg.n_layers == 7
        assert max_output_diff(m, g, 97) < TOL


def test_grow_depth_copy_mode_changes_outputs():
    m = trained_like()
    assert max_output_diff(m, grow_depth(m, 6, mode="copy"), 97) > 1e-3


def test_grow_width_preserves_outputs():
    for tie in (True, False):
        m = trained_like(tie)
        g = grow_width(m, 128)
        assert g.cfg.d_model == 128 and g.cfg.n_heads == 8 and g.cfg.ffn_hidden >= m.cfg.ffn_hidden
        assert max_output_diff(m, g, 97) < TOL


def test_grow_width_then_depth_repeatedly():
    m = trained_like()
    g = grow_depth(grow_width(m, 96), 5)
    g = grow_depth(grow_width(g, 160, ffn_hidden=512), 9)
    assert max_output_diff(m, g, 97) < TOL


def test_new_capacity_learns():
    """After a few optimizer steps the new (zero-initialized) weights must move."""
    torch.manual_seed(1)
    m = grow_depth(grow_width(trained_like(), 96), 5).float()
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
    x = torch.randint(0, 97, (8, 32))
    for _ in range(3):
        _, loss = m(x[:, :-1], x[:, 1:])
        loss.backward()
        opt.step()
        opt.zero_grad()
    d0 = 64
    assert m.tok_emb.weight[:, d0:].abs().sum() > 0, "new embedding dims never trained"
    assert m.layers[0].attn.wo.weight[d0:, :].abs().sum() > 0, "new residual dims never written"
    assert m.layers[0].ffn.w2.weight[:, -10:].abs().sum() > 0, "new FFN units never used"
    assert m.layers[1].attn.wo.weight.abs().sum() > 0, "identity layer never trained"


def test_checkpoint_roundtrip():
    m = trained_like().float()
    with tempfile.TemporaryDirectory() as d:
        save_checkpoint(d, m, {"history": [{"event": "test"}]})
        m2, meta = load_checkpoint(d)
    assert meta["history"][0]["event"] == "test"
    assert m2.cfg == m.cfg
    assert max_output_diff(m, m2, 97) == 0.0


if __name__ == "__main__":
    tests = [v for k, v in dict(globals()).items() if k.startswith("test_")]
    for fn in tests:
        fn()
        print(f"ok  {fn.__name__}")
    print(f"\nall {len(tests)} tests passed")
