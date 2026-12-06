"""Token data: flat uint16 binary files (train.bin / val.bin) made by prepare_data.py."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch


def read_data_meta(data_dir) -> dict:
    p = Path(data_dir) / "meta.json"
    if not p.exists():
        raise FileNotFoundError(f"{p} not found — run prepare_data.py first")
    return json.loads(p.read_text(encoding="utf-8"))


class TokenSampler:
    """Samples random (input, target) windows from a token file."""

    def __init__(self, data_dir, split: str, seq_len: int, device, seed: int = 0) -> None:
        path = Path(data_dir) / f"{split}.bin"
        self.data = np.memmap(path, dtype=np.uint16, mode="r")
        if len(self.data) <= seq_len + 1:
            raise ValueError(f"{path} has only {len(self.data)} tokens; need more than seq_len={seq_len}")
        self.seq_len = seq_len
        self.device = torch.device(device)
        self.rng = np.random.default_rng(seed)

    def batch(self, batch_size: int) -> tuple[torch.Tensor, torch.Tensor]:
        T = self.seq_len
        ix = self.rng.integers(0, len(self.data) - T - 1, size=batch_size)
        chunk = np.stack([self.data[i : i + T + 1] for i in ix]).astype(np.int64)
        xy = torch.from_numpy(chunk)
        if self.device.type == "cuda":
            xy = xy.pin_memory().to(self.device, non_blocking=True)
        else:
            xy = xy.to(self.device)
        return xy[:, :-1], xy[:, 1:]
