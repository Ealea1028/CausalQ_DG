"""Selected-layer visual prompts for the SCS mechanism comparison."""

import math

import torch
from torch import nn
from torch.nn import functional as F


class SelectedVPT(nn.Module):
    num_classes = 19
    slots_per_class = 2
    num_prompts = num_classes * slots_per_class

    def __init__(self, backbone_dim: int, width: int, layers: tuple[int, ...]):
        super().__init__()
        if min(backbone_dim, width) < 1 or not layers or tuple(sorted(set(layers))) != layers or layers[0] < 1:
            raise ValueError("Expected positive VPT widths and ordered one-based blocks")
        self.layers = layers
        self.query_bank = nn.Parameter(torch.empty(len(layers), self.num_classes, self.slots_per_class, width))
        nn.init.normal_(self.query_bank, std=0.02)
        self.projections = nn.ModuleDict({str(layer): nn.Linear(width, backbone_dim, bias=False) for layer in layers})

    def apply_block(self, layer, block, tokens, prefix, layer_kwargs, *, return_aux=False, observe=None):
        bank = self.query_bank[self.layers.index(layer)].flatten(0, 1)
        projection = self.projections[str(layer)]
        prompts = projection(bank).to(tokens.dtype).expand(tokens.shape[0], -1, -1)
        # Spatial patches remain the final sequence entries for native DINOv3 RoPE.
        augmented = block(torch.cat((tokens[:, :prefix], prompts, tokens[:, prefix:]), dim=1), **layer_kwargs)
        special, contextual, patches = augmented.split(
            (prefix, self.num_prompts, tokens.shape[1] - prefix), dim=1,
        )
        aux = None
        if return_aux or observe is not None:
            # Reuse the prompt projection to express both outputs in the same latent width.
            with torch.autocast(patches.device.type, enabled=False):
                down = projection.weight.float().T
                memory = F.linear(contextual.float(), down)
                patch_latent = F.linear(patches.float(), down)
                affinity = (F.normalize(patch_latent, dim=-1) @ F.normalize(memory, dim=-1).transpose(1, 2)) / 0.1
                grouped = affinity.unflatten(-1, (self.num_classes, self.slots_per_class))
                if return_aux:
                    aux = grouped.logsumexp(-1) - math.log(self.slots_per_class)
                if observe is not None:
                    observe(layer, memory, affinity.softmax(-1), grouped.softmax(-1), prompts)
        return torch.cat((special, patches), dim=1), aux
