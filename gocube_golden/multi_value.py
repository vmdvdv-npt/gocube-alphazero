"""Komi thresholds on a single terminal *area* distribution.

All margins and outcomes here are for the player to move. A threshold changes
the scoring of a fixed continuation, never the conditioning of its policy.
"""
from __future__ import annotations

import torch
from torch import Tensor
from torch.nn import functional as F

KOMI = (1.5, 2.5, 3.5, 4.5, 5.5, 6.5)
BOARD_SIZES = (9, 13, 16, 19)
AREA_CHANNELS = 32


def check_condition(size, komi, *, inference_only=False):
    """Training and inference share sizes. Keep inference_only for existing callers."""
    if size not in BOARD_SIZES:
        raise ValueError(f"V5 requires a square torus with size in {BOARD_SIZES}")
    if komi not in KOMI:
        raise ValueError("Unsupported V5 komi")


def area_margin(ownership: Tensor) -> Tensor:
    """Validated learner classes are own=0, opponent=1 and neutral=2."""
    return (ownership == 0).sum(1) - (ownership == 1).sum(1)


def _thresholds(color: Tensor, komi) -> Tensor:
    # Plane 2: black +1, white -1. White receives the bonus.
    if komi is KOMI:
        komi = torch.arange(KOMI[0], KOMI[-1] + 1, device=color.device)
    elif not isinstance(komi, (float, int)):
        komi = torch.as_tensor(komi, device=color.device, dtype=torch.float32)
    return color.float()[:, None] * komi


def outcome_labels(area: Tensor, color: Tensor, komi=KOMI) -> Tensor:
    """Return class indices [batch, komi] in W/D/L order."""
    return 1 - (area[:, None] - _thresholds(color, komi)).sign().long()


def _bins(logits: Tensor) -> Tensor:
    if logits.ndim != 2 or logits.shape[1] % 2 != 1:
        raise ValueError("Expected centered integer area bins [batch, 2*points+1]")
    points = logits.shape[1] // 2
    return torch.arange(-points, points + 1, device=logits.device)


def score_wdl(logits: Tensor, color: Tensor, komi=KOMI) -> Tensor:
    """Integrate each side of every threshold, including exact ties if any."""
    delta = _bins(logits) - _thresholds(color, komi).unsqueeze(-1)
    mass = logits.float().softmax(-1)[:, None, :]
    return torch.stack([(mass * mask).sum(-1) for mask in
                        (delta > 0, delta == 0, delta < 0)], dim=-1)


def _masked_mean(values, mask):
    if mask is None:
        return values.mean()
    return values.masked_fill(~mask, 0).sum() / mask.sum().clamp_min(1)


def distribution_losses(logits: Tensor, area: Tensor, color: Tensor, *,
                        area_mask=None, label_mask=None) -> dict[str, Tensor]:
    """Categorical score NLL and mean NLL of the six threshold outcomes.

    area_mask [B] removes a row from both terms. label_mask [B,6] can
    additionally omit individual thresholds. Replay validation requires
    all four historical targets independently of these auxiliary masks.
    """
    bins = _bins(logits)
    if area_mask is not None:
        if area_mask.dtype != torch.bool or area_mask.shape != area.shape:
            raise ValueError("Invalid area mask")
        area = area.masked_fill(~area_mask, 0)
    labels = outcome_labels(area, color)
    if label_mask is not None and (label_mask.dtype != torch.bool or label_mask.shape != labels.shape):
        raise ValueError("Invalid threshold mask")
    if area_mask is not None:
        valid = area_mask[:, None].expand_as(labels)
        label_mask = valid if label_mask is None else valid & label_mask

    log_mass = F.log_softmax(logits.float(), dim=1)
    score = F.nll_loss(log_mass, area + logits.shape[1] // 2, reduction="none")
    # Half-integer komi and integer area exclude draws. Sum in log space
    # so even a very unlikely correct tail retains a learning gradient.
    winning = bins > _thresholds(color, KOMI).unsqueeze(-1)
    selected = winning == (labels == 0).unsqueeze(-1)
    nll = -torch.logsumexp(log_mass[:, None, :].masked_fill(~selected, -torch.inf), dim=-1)
    return {"area_nll": _masked_mean(score, area_mask), "mlv_nll": _masked_mean(nll, label_mask)}
