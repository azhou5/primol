from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class InfoNCELoss(nn.Module):
    """Multi-positive cosine InfoNCE loss over variable-length fragment sets."""

    def __init__(self, temperature: float = 0.1):
        super().__init__()
        self.temperature = float(temperature)

    def forward(
        self,
        anchor: torch.Tensor,
        positives: torch.Tensor,
        negatives: torch.Tensor,
        pos_mask: torch.Tensor,
        neg_mask: torch.Tensor,
    ) -> torch.Tensor:
        anchor = F.normalize(anchor, dim=-1)
        positives = F.normalize(positives, dim=-1)
        negatives = F.normalize(negatives, dim=-1)

        sim_pos = (anchor.unsqueeze(1) * positives).sum(dim=-1) / self.temperature
        sim_neg = (anchor.unsqueeze(1) * negatives).sum(dim=-1) / self.temperature

        sim_all = torch.cat(
            [sim_pos.masked_fill(~pos_mask, -1e9), sim_neg.masked_fill(~neg_mask, -1e9)],
            dim=1,
        )
        log_denom = torch.logsumexp(sim_all, dim=1, keepdim=True)
        log_probs = (sim_pos - log_denom) * pos_mask.float()

        n_pos = pos_mask.sum(dim=1)
        per_sample = -log_probs.sum(dim=1) / torch.clamp(n_pos, min=1.0)
        valid = (n_pos > 0).float()
        return (per_sample * valid).sum() / torch.clamp(valid.sum(), min=1.0)


def scheduled_alpha(
    epoch: int,
    max_epochs: int,
    alpha: float,
    schedule: str = "constant",
    warm_start_epochs: int = 25,
    ramp_epochs: int = 25,
) -> float:
    if epoch < warm_start_epochs:
        return 0.0
    if schedule == "linear_ramp":
        ramp = ramp_epochs if ramp_epochs > 0 else max(1, int(round(0.1 * max_epochs)))
        progress = min(max(epoch - warm_start_epochs, 0) / float(ramp), 1.0)
        return float(alpha) * progress
    if schedule == "cosine_decay":
        span = max(1, max_epochs - warm_start_epochs)
        progress = min(max((epoch - warm_start_epochs) / float(span), 0.0), 1.0)
        return float(alpha) * 0.5 * (1.0 + math.cos(math.pi * progress))
    return float(alpha)
