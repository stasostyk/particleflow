"""Synthetic-size events built from REAL ColliderML elements (see extract_real_pool.py).

sample(size, generator) returns a (size, 17) FP32 event:

* size <= largest pool event: pick one real event with at least `size` elements
  and keep a random subset of `size` of them (no replacement, original order, so
  tracks stay before clusters). Every element is real and comes from one collision.
* size > largest pool event: pooled fallback. Draw round(f * size) tracks and the
  rest clusters, with replacement, from all pool events (f = mean track fraction).

Deterministic for a given pool file, size, generator state and device.
"""
from __future__ import annotations

from pathlib import Path

import torch


class RealEventPool:
    def __init__(self, path: str | Path, device):
        data = torch.load(path, map_location="cpu", weights_only=False)
        self.device = torch.device(device)
        self.rows = data["rows"].to(self.device, torch.float32)
        self.offsets = data["offsets"].tolist()
        self.lengths = [b - a for a, b in zip(self.offsets[:-1], self.offsets[1:])]
        self.max_length = max(self.lengths)
        self.meta = data["meta"]
        self.track_fraction = float(self.meta["track_fraction_mean"])
        is_track = self.rows[:, 0] == 1
        self.track_rows = self.rows[is_track]
        self.cluster_rows = self.rows[~is_track]
        if self.rows.shape[1] != 17 or not len(self.track_rows) or not len(self.cluster_rows):
            raise ValueError(f"{path}: not a valid real-element pool")

    def sample(self, size: int, generator: torch.Generator) -> torch.Tensor:
        if size < 1:
            raise ValueError("size must be >= 1")
        candidates = [i for i, n in enumerate(self.lengths) if n >= size]
        if candidates:
            pick = candidates[int(torch.randint(len(candidates), (1,), generator=generator,
                                                device=self.device))]
            start, length = self.offsets[pick], self.lengths[pick]
            keep = torch.randperm(length, generator=generator, device=self.device)[:size]
            return self.rows[start + keep.sort().values]
        n_trk = min(size, max(0, round(self.track_fraction * size)))
        t = torch.randint(len(self.track_rows), (n_trk,), generator=generator, device=self.device)
        c = torch.randint(len(self.cluster_rows), (size - n_trk,), generator=generator, device=self.device)
        return torch.cat([self.track_rows[t], self.cluster_rows[c]])
