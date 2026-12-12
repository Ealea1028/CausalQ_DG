"""Matched terminal CausalQ readout using unmodified DINO and REIN features."""

import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .query_segmentor import GroupedCausalQueryBank, QueryCrossAttention, QueryResidualHead


class TerminalCausalQ(nn.Module):
    """Read final Patch tokens once and adjust only REIN's semantic scores."""

    def __init__(
        self, backbone_dim: int, width: int, *, num_classes: int = 19, queries_per_class: int = 2,
        num_heads: int = 4, last_layer: int = 24,
    ):
        super().__init__()
        self.last_layer = last_layer
        self.patch_projection = nn.Linear(backbone_dim, width, bias=False)
        self.query_bank = GroupedCausalQueryBank(
            width, num_classes=num_classes, queries_per_class=queries_per_class,
        )
        self.read = QueryCrossAttention(width, num_heads=num_heads)
        self.readout = QueryResidualHead(
            width, num_classes=num_classes, queries_per_class=queries_per_class, temperature=0.1,
        )

    def forward(
        self, patches: Tensor, grid: tuple[int, int], *, patch_valid: Tensor | None = None, observe=None,
    ) -> Tensor:
        if patch_valid is not None and (
            patch_valid.shape != patches.shape[:2] or patch_valid.dtype != torch.bool
            or patch_valid.device != patches.device or not patch_valid.any(dim=1).all()
        ):
            raise ValueError("Expected a boolean patch mask with a valid token per image")
        latent = self.patch_projection(patches.float())
        bank = self.query_bank(patches.shape[0])
        queries = bank.flatten(1, 2)
        if patch_valid is None:
            memory = self.read(queries, latent)
        else:
            # The historical reader's contract is a dense sequence. Read each
            # padded sample separately using only its valid spatial tokens.
            memory = torch.cat([
                self.read(query.unsqueeze(0), tokens[valid].unsqueeze(0))
                for query, tokens, valid in zip(queries, latent, patch_valid, strict=True)
            ])
        scores = self.readout.query_scores(latent, memory.reshape_as(bank), grid_size=grid)
        if observe is not None:
            with torch.no_grad():
                affinity = scores.flatten(3).permute(0, 3, 1, 2)
                slot_mass = affinity.flatten(2).softmax(-1)
                conditional = affinity.softmax(-1)
            observe(self.last_layer, memory, slot_mass, conditional, queries)
        residual = scores.logsumexp(dim=2) - math.log(self.query_bank.queries_per_class)
        residual = residual * self.readout.alpha.tanh()
        if patch_valid is not None:
            residual = residual.masked_fill(~patch_valid.reshape(-1, 1, *grid), 0)
        return residual

    def log_factor(self, features, size, *, patch_valid=None, observe=None):
        residual = self(features.patch_tokens, features.patch_map.shape[-2:],
                        patch_valid=patch_valid, observe=observe)
        return F.interpolate(residual, size=size, mode="bilinear", align_corners=False)


def mask2former_semantic_scores(class_logits, mask_logits, size):
    """Build training evidence with the same class and mask transforms as REIN predict."""
    class_prob = class_logits.softmax(-1)[..., :-1]
    # Upsample one image at a time to bound the FP32 per-query mask allocation.
    return torch.stack([
        classes.transpose(0, 1) @ F.interpolate(mask[None], size=size, mode="bilinear",
                                               align_corners=False)[0].sigmoid().flatten(1)
        for classes, mask in zip(class_prob, mask_logits, strict=True)
    ]).reshape(class_logits.shape[0], class_prob.shape[-1], *size)
