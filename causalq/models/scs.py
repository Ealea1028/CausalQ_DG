"""Class queries and selected-layer Read–Write injection."""

from copy import deepcopy
from dataclasses import dataclass
import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F


@dataclass(frozen=True)
class SCSConfig:
    backbone_dim: int = 1024
    bottleneck_dim: int = 128
    num_classes: int = 19
    queries_per_class: int = 2
    num_heads: int = 4
    selected_layers: tuple[int, ...] = (12, 16, 20, 24)
    aux_temperature: float = 0.1
    read_enabled: bool = True
    query_sharing: str = "shared"
    aux_mode: str = "last_selected"
    attention_sharing: str = "shared"

    @classmethod
    def from_recipe(cls, recipe) -> "SCSConfig | None":
        layers = tuple(recipe["layers"])
        if not layers:
            return None
        return cls(selected_layers=layers, bottleneck_dim=recipe.get("bottleneck_dim", cls.bottleneck_dim),
                   queries_per_class=recipe.get("queries_per_class", cls.queries_per_class),
                   read_enabled=recipe.get("read_enabled", True),
                   query_sharing=recipe.get("query_sharing", "shared"),
                   aux_mode=recipe.get("aux_mode", "last_selected"),
                   attention_sharing=recipe.get("attention_sharing", "shared"))

    def __post_init__(self) -> None:
        if min(self.backbone_dim, self.bottleneck_dim, self.num_classes,
               self.queries_per_class, self.num_heads) < 1:
            raise ValueError("SCS dimensions, queries and heads must be positive")
        if self.bottleneck_dim % self.num_heads:
            raise ValueError("SCS bottleneck dimension must be divisible by the number of heads")
        if (not self.selected_layers or self.selected_layers[0] < 1
                or tuple(sorted(set(self.selected_layers))) != self.selected_layers):
            raise ValueError("SCS layers must be distinct, sorted and one-based")
        if not math.isfinite(self.aux_temperature) or self.aux_temperature <= 0:
            raise ValueError("SCS auxiliary temperature must be finite and positive")
        if not isinstance(self.read_enabled, bool):
            raise ValueError("SCS read_enabled must be a boolean")
        if self.query_sharing not in ("shared", "independent"):
            raise ValueError("SCS query_sharing must be shared or independent")
        if self.aux_mode not in ("last_selected", "all_selected_mean"):
            raise ValueError("SCS aux_mode must be last_selected or all_selected_mean")
        if self.attention_sharing not in ("shared", "independent"):
            raise ValueError("SCS attention_sharing must be shared or independent")

    @property
    def parameter_count(self) -> int:
        dim, width = self.backbone_dim, self.bottleneck_dim
        bridge = 2 * dim * width + 2 * dim + 2 * width
        banks = 1 if self.query_sharing == "shared" else len(self.selected_layers)
        attention_groups = 1 if self.attention_sharing == "shared" else len(self.selected_layers)
        attention = 4 * width**2 * attention_groups
        shared = (banks * self.num_classes * self.queries_per_class + 2) * width
        if self.read_enabled:
            shared += 2 * width
            attention *= 2
        return len(self.selected_layers) * bridge + shared + attention


class LayerBridge(nn.Module):
    def __init__(self, dim: int, width: int):
        super().__init__()
        self.input_norm = nn.LayerNorm(dim)
        self.down = nn.Linear(dim, width, bias=False)
        self.latent_norm = nn.LayerNorm(width)
        self.up = nn.Linear(width, dim, bias=False)
        nn.init.zeros_(self.up.weight)


class SCSInjector(nn.Module):
    def __init__(self, config: SCSConfig):
        super().__init__()
        self.config = config
        width = config.bottleneck_dim
        query_bank = torch.empty(config.num_classes, config.queries_per_class, width)
        nn.init.normal_(query_bank, std=0.02)
        if config.query_sharing == "independent":
            # Start from the same values as the shared arm, then learn each layer's slots independently.
            query_bank = query_bank.repeat(len(config.selected_layers), 1, 1, 1)
        self.query_bank = nn.Parameter(query_bank)
        self.query_norm = nn.LayerNorm(width) if config.read_enabled else None
        self.memory_norm = nn.LayerNorm(width)
        # Consume the same initialization draws so both arms start with identical Write and bridges.
        read = nn.MultiheadAttention(width, config.num_heads, bias=False, batch_first=True)
        self.read = read if config.read_enabled else None
        self.write = nn.MultiheadAttention(width, config.num_heads, bias=False, batch_first=True)
        if config.attention_sharing == "independent":
            # Retain the shared arm's initialization and RNG sequence with independent weights.
            if self.read is not None:
                self.read = nn.ModuleDict({str(layer): deepcopy(self.read) for layer in config.selected_layers})
            self.write = nn.ModuleDict({str(layer): deepcopy(self.write) for layer in config.selected_layers})
        self.bridges = nn.ModuleDict({
            str(layer): LayerBridge(config.backbone_dim, width) for layer in config.selected_layers
        })

    def forward(
        self, layer: int, patches: Tensor, *, patch_valid: Tensor | None = None,
        return_aux: bool = False, observe=None, value_transform=None, action="11", read_visible=None,
    ) -> tuple[Tensor, Tensor | None]:
        if patches.ndim != 3 or patches.shape[-1] != self.config.backbone_dim or not patches.shape[1]:
            raise ValueError("Expected a nonempty [B, N, D] spatial patch sequence")
        if patch_valid is not None and (
            patch_valid.shape != patches.shape[:2] or patch_valid.dtype != torch.bool
            or patch_valid.device != patches.device or not patch_valid.any(dim=1).all()
        ):
            raise ValueError("Expected a boolean patch mask on the patch device with a valid token per image")

        if action not in ("off", "00", "10", "01", "11"):
            raise ValueError(f"Unknown SCS Write action: {action}")
        if action == "off":
            return patches, None
        bridge = self.bridges[str(layer)]
        latent = bridge.latent_norm(bridge.down(bridge.input_norm(patches)))
        bank = self.query_bank
        if self.config.query_sharing == "independent":
            bank = bank[self.config.selected_layers.index(layer)]
        query = bank.flatten(0, 1).unsqueeze(0).expand(patches.shape[0], -1, -1)
        read, write = self.read, self.write
        if self.config.attention_sharing == "independent":
            read = read[str(layer)] if read is not None else None
            write = write[str(layer)]
        memory_input = query
        if read is not None and action != "00":
            visible = patch_valid
            if read_visible is not None:
                if (read_visible.dtype != torch.bool or read_visible.shape != patches.shape[:2]
                        or read_visible.device != patches.device):
                    raise ValueError("Expected a boolean read_visible mask matching the patches")
                visible = read_visible if patch_valid is None else read_visible & patch_valid
                if not visible.any(dim=1).all():
                    raise ValueError("Read needs a visible valid patch in every image")
            retrieved, _ = read(self.query_norm(query), latent, latent,
                                key_padding_mask=None if visible is None else ~visible,
                                need_weights=False)
            memory_input = query + retrieved
        memory = self.memory_norm(memory_input)
        static = self.memory_norm(query) if action in ("10", "01") else memory
        keys = memory if action[0] == "1" else static
        values = memory if action[1] == "1" else static
        if value_transform is not None:
            values = value_transform(values)
        write_output, _ = write(latent, keys, values, need_weights=False)
        if observe is not None:
            with torch.no_grad():
                _, weights = write(latent, keys, values, need_weights=True, average_attn_weights=False)
                scores = self._aux_affinities(latent, memory).softmax(dim=-1)
                weights = weights.float().mean(dim=1)
                weights = weights / weights.sum(dim=-1, keepdim=True)
            observe(layer, memory, weights, scores, query)
        delta = bridge.up(write_output).to(patches.dtype)
        if patch_valid is not None:
            delta = delta.masked_fill(~patch_valid.unsqueeze(-1), 0)
        aux = self._aux_scores(latent, memory) if return_aux else None
        return patches + delta, aux

    def _aux_scores(self, latent: Tensor, memory: Tensor) -> Tensor:
        return self._aux_affinities(latent, memory).logsumexp(dim=-1) - math.log(self.config.queries_per_class)

    def _aux_affinities(self, latent: Tensor, memory: Tensor) -> Tensor:
        config = self.config
        with torch.autocast(latent.device.type, enabled=False):
            scores = F.normalize(latent.float(), dim=-1) @ F.normalize(memory.float(), dim=-1).transpose(1, 2)
            return (scores / config.aux_temperature).unflatten(
                -1, (config.num_classes, config.queries_per_class)
            )


def scs_auxiliary_loss(logits: Tensor | tuple[Tensor, ...], labels: Tensor, ignore_index: int = 255) -> Tensor:
    """Average labeled-pixel CE, with equal weight per supervised layer."""
    if isinstance(logits, tuple):
        return torch.stack([scs_auxiliary_loss(layer, labels, ignore_index) for layer in logits]).mean()
    if logits.ndim != 4 or labels.ndim != 3 or logits.shape[0] != labels.shape[0]:
        raise ValueError("Expected auxiliary logits [B, C, h, w] and labels [B, H, W]")
    resized = F.interpolate(logits.float(), size=labels.shape[-2:], mode="bilinear", align_corners=False)
    total = F.cross_entropy(resized, labels, ignore_index=ignore_index, reduction="sum")
    return total / (labels != ignore_index).sum().clamp_min(1)
