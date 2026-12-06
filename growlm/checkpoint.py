"""Checkpoint format (one directory per checkpoint):

    config.json        model architecture (ModelConfig)
    model.safetensors  weights
    meta.json          training progress + full growth history
    optimizer.pt       optimizer state (only for resuming a run; not released)
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from .model import GrowLM, ModelConfig


def _atomic_write_text(path: Path, text: str) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def save_checkpoint(path, model: GrowLM, meta: dict, optimizer: torch.optim.Optimizer | None = None) -> None:
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)

    state = {k: v.detach().to("cpu").contiguous() for k, v in model.state_dict().items()}
    tmp = path / "model.safetensors.tmp"
    save_file(state, str(tmp), metadata={"format": "pt"})
    os.replace(tmp, path / "model.safetensors")

    _atomic_write_text(path / "config.json", json.dumps(model.cfg.to_dict(), indent=2))
    _atomic_write_text(path / "meta.json", json.dumps(meta, indent=2))

    opt_path = path / "optimizer.pt"
    if optimizer is not None:
        tmp = path / "optimizer.pt.tmp"
        torch.save(optimizer.state_dict(), tmp)
        os.replace(tmp, opt_path)
    elif opt_path.exists():
        opt_path.unlink()  # stale: belongs to a different model shape


def load_checkpoint(path, device="cpu") -> tuple[GrowLM, dict]:
    path = Path(path)
    cfg = ModelConfig.from_dict(json.loads((path / "config.json").read_text(encoding="utf-8")))
    model = GrowLM(cfg)
    model.load_state_dict(load_file(str(path / "model.safetensors")))
    model.to(device)
    meta_path = path / "meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    return model, meta


def load_optimizer_state(path, optimizer: torch.optim.Optimizer) -> bool:
    opt_path = Path(path) / "optimizer.pt"
    if not opt_path.exists():
        return False
    optimizer.load_state_dict(torch.load(opt_path, map_location="cpu", weights_only=True))
    return True
