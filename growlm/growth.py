"""Model growth operations.

Both operations are *function-preserving* by default: right after growing, the
bigger model produces the same outputs as the smaller one, so no learning is
lost. Training then teaches the new capacity something useful.

grow_depth  — add layers. Each new layer is a copy of an existing layer whose
              output projections (attn ``wo``, ffn ``w2``) are zeroed, so it
              starts as an identity function (LLaMA-Pro style). ``mode="copy"``
              keeps the copied weights instead (SOLAR style, not preserving).

grow_width  — increase ``d_model`` (adds attention heads, keeps ``head_dim``)
              and optionally ``ffn_hidden``. New residual dimensions start at
              zero; new heads / hidden units start random but their outputs
              are zeroed; RMSNorm weights and eps are rescaled so the
              normalization of the old dimensions is unchanged.
"""

from __future__ import annotations

import math
from dataclasses import replace

import torch

from .model import GrowLM, default_ffn_hidden


def _new_like(model: GrowLM, cfg) -> GrowLM:
    p = next(model.parameters())
    return GrowLM(cfg).to(device=p.device, dtype=p.dtype)


def depth_plan(old_layers: int, new_layers: int) -> list[tuple[int, bool]]:
    """Where to insert copies. Returns [(source_layer, is_new_copy), ...].

    Extra copies are spread evenly; each copy is inserted right after its source.
    """
    extra = new_layers - old_layers
    copies = [extra // old_layers] * old_layers
    rem = extra % old_layers
    for i in range(rem):
        copies[int((i + 0.5) * old_layers / rem)] += 1
    plan = []
    for src in range(old_layers):
        plan.append((src, False))
        plan.extend((src, True) for _ in range(copies[src]))
    return plan


@torch.no_grad()
def grow_depth(model: GrowLM, n_layers: int, mode: str = "identity") -> GrowLM:
    if n_layers <= model.cfg.n_layers:
        raise ValueError(f"n_layers must grow: {model.cfg.n_layers} -> {n_layers}")
    if mode not in ("identity", "copy"):
        raise ValueError("mode must be 'identity' or 'copy'")

    new = _new_like(model, replace(model.cfg, n_layers=n_layers))
    new.tok_emb.load_state_dict(model.tok_emb.state_dict())
    new.norm.load_state_dict(model.norm.state_dict())
    if model.lm_head is not None:
        new.lm_head.load_state_dict(model.lm_head.state_dict())

    for j, (src, is_copy) in enumerate(depth_plan(model.cfg.n_layers, n_layers)):
        new.layers[j].load_state_dict(model.layers[src].state_dict())
        if is_copy and mode == "identity":
            new.layers[j].attn.wo.weight.zero_()
            new.layers[j].ffn.w2.weight.zero_()
    return new


def _copy_reader(new_w: torch.Tensor, old_w: torch.Tensor) -> None:
    """Matrices that READ the residual stream (wq/wk/wv/w1/w3): shape (out, d).

    Old outputs: copy old block, ignore new residual dims (zero).
    New outputs (new heads / hidden units): keep their random init so they can
    learn something different from the existing ones.
    """
    o, i = old_w.shape
    new_w[:o, :] = 0
    new_w[:o, :i] = old_w


def _copy_writer(new_w: torch.Tensor, old_w: torch.Tensor) -> None:
    """Matrices that WRITE to the residual stream or read new units (wo/w2).

    Everything zero except the old block, so new heads / hidden units have no
    effect yet and the new residual dims stay exactly zero.
    """
    o, i = old_w.shape
    new_w.zero_()
    new_w[:o, :i] = old_w


@torch.no_grad()
def grow_width(model: GrowLM, d_model: int, ffn_hidden: int | None = None) -> GrowLM:
    old = model.cfg
    d0, d1 = old.d_model, d_model
    if d1 <= d0:
        raise ValueError(f"d_model must grow: {d0} -> {d1}")
    if d1 % old.head_dim:
        raise ValueError(f"d_model ({d1}) must be a multiple of head_dim ({old.head_dim})")
    h1 = ffn_hidden or max(default_ffn_hidden(d1), old.ffn_hidden)
    if h1 < old.ffn_hidden:
        raise ValueError(f"ffn_hidden can't shrink: {old.ffn_hidden} -> {h1}")

    # With x padded by zeros, mean(x^2) shrinks by r = d0/d1. Scaling the norm
    # weight by sqrt(r) and eps by r makes the old dims' output identical.
    r = d0 / d1
    new = _new_like(model, replace(old, d_model=d1, ffn_hidden=h1, norm_eps=old.norm_eps * r))

    def copy_norm(n_new, n_old):
        n_new.weight.fill_(math.sqrt(r))
        n_new.weight[:d0] = n_old.weight * math.sqrt(r)

    # Embedding (and tied head): new dims zero -> new residual dims start at 0.
    new.tok_emb.weight.zero_()
    new.tok_emb.weight[:, :d0] = model.tok_emb.weight
    if model.lm_head is not None:  # untied head: (vocab, d) — new input dims zero
        _copy_writer(new.lm_head.weight, model.lm_head.weight)
    copy_norm(new.norm, model.norm)

    for ln, lo in zip(new.layers, model.layers):
        copy_norm(ln.attn_norm, lo.attn_norm)
        copy_norm(ln.ffn_norm, lo.ffn_norm)
        for name in ("wq", "wk", "wv"):
            _copy_reader(getattr(ln.attn, name).weight, getattr(lo.attn, name).weight)
        _copy_writer(ln.attn.wo.weight, lo.attn.wo.weight)
        _copy_reader(ln.ffn.w1.weight, lo.ffn.w1.weight)
        _copy_reader(ln.ffn.w3.weight, lo.ffn.w3.weight)
        _copy_writer(ln.ffn.w2.weight, lo.ffn.w2.weight)
    return new


@torch.no_grad()
def max_output_diff(a: GrowLM, b: GrowLM, vocab_size: int, seq_len: int = 64, batch: int = 4, seed: int = 0) -> float:
    """Largest absolute difference in log-probs between two models on random tokens."""
    g = torch.Generator().manual_seed(seed)
    idx = torch.randint(0, vocab_size, (batch, seq_len), generator=g)
    dev = next(a.parameters()).device
    la = torch.log_softmax(a.eval()(idx.to(dev))[0].double(), -1)
    lb = torch.log_softmax(b.eval()(idx.to(dev))[0].double(), -1)
    return (la - lb).abs().max().item()
