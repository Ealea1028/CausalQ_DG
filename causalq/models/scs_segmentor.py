"""Frozen DINO with REIN feature taps and an optional SCS injector."""

from pathlib import Path
from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from causalq.rein_head import load_rein_mask2former_head
from .dinov2_wrapper import DINOv2Backbone
from .dinov3_wrapper import DINOv3Backbone, DINOv3Features
from .scs import SCSConfig, SCSInjector, scs_auxiliary_loss
from .scs_terminal import TerminalCausalQ, mask2former_semantic_scores
from .scs_vpt import SelectedVPT


REIN_TAPS = (8, 12, 16, 24)


@dataclass(frozen=True)
class WritePrefix:
    layer: int
    tokens: Tensor
    taps: tuple[Tensor, ...]
    block_kwargs: dict


def _patch_map(patches: Tensor, grid: tuple[int, int]) -> Tensor:
    return patches.transpose(1, 2).reshape(patches.shape[0], patches.shape[2], *grid).contiguous()


class SCSBackbone(nn.Module):
    def __init__(
        self, backbone: DINOv2Backbone | DINOv3Backbone, config: SCSConfig | None,
        *, taps: tuple[int, ...] = REIN_TAPS, prompt_width: int | None = None, prompt_layers: tuple[int, ...] = (),
    ):
        super().__init__()
        self.backbone = backbone.requires_grad_(False).eval()
        self.is_dino2 = isinstance(backbone, DINOv2Backbone)
        self.prefix_tokens = 1 if self.is_dino2 else backbone.num_prefix_tokens
        layers = backbone.model.blocks if self.is_dino2 else backbone.model.layer
        if not taps or tuple(sorted(set(taps))) != taps or not 1 <= taps[0] <= taps[-1] <= len(layers):
            raise ValueError("Expected ordered, one-based backbone taps")
        if config is not None and (config.backbone_dim != backbone.hidden_size
                                   or config.selected_layers[-1] > taps[-1]):
            raise ValueError("SCS injection must match backbone width and precede the last tap")
        self.taps = taps
        self.injector = SCSInjector(config) if config is not None else None
        self.prompter = None
        if prompt_width is not None:
            if config is not None or not prompt_layers or prompt_layers[-1] > taps[-1]:
                raise ValueError("VPT requires its own selected layers before or at the last tap")
            self.prompter = SelectedVPT(backbone.hidden_size, prompt_width, prompt_layers)

    @classmethod
    def from_recipe(cls, backbone, recipe):
        width = recipe.get("prompt_width")
        if width is not None:
            return cls(backbone, None, prompt_width=width, prompt_layers=tuple(recipe["layers"]))
        return cls(backbone, SCSConfig.from_recipe(recipe))

    def train(self, mode: bool = True):
        super().train(mode)
        self.backbone.eval()
        return self

    def forward(
        self, images: Tensor, *, return_aux: bool = False, patch_valid: Tensor | None = None,
        inject: bool = True, disabled_layers=(), observe=None, value_transforms=None,
        actions=None, capture_prefix=None, resume_prefix: WritePrefix | None = None, read_visible=None,
    ) -> tuple[DINOv3Features, Tensor | tuple[Tensor, ...] | None]:
        if images.ndim != 4 or images.shape[1] != 3:
            raise ValueError("Expected [B, 3, H, W] RGB images")
        ph, pw = self.backbone.patch_size
        h, w = images.shape[-2:]
        if h % ph or w % pw or h < ph or w < pw:
            raise ValueError("Expected a nonempty grid aligned to the backbone patch size")
        grid = (h // ph, w // pw)
        model = self.backbone.model
        layers = model.blocks if self.is_dino2 else model.layer
        if resume_prefix is not None or capture_prefix is not None:
            if self.training or return_aux or self.injector is None or self.prompter is not None:
                raise ValueError("Prefix replay requires an evaluation-mode SCS diagnostic")
        if resume_prefix is not None:
            tokens, layer_kwargs = resume_prefix.tokens, resume_prefix.block_kwargs
        elif self.is_dino2:
            patches = model.patch_embed(images)
            cls = model.cls_token.to(patches.dtype).expand(images.shape[0], -1, -1)
            tokens = torch.cat((cls, patches), dim=1) + model.position(h, w, patches.dtype)
            layer_kwargs = {}
        else:
            images = images.to(model.embeddings.patch_embeddings.weight.dtype)
            tokens = model.embeddings(images, bool_masked_pos=None)
            layer_kwargs = {"attention_mask": None, "position_embeddings": model.rope_embeddings(images)}

        prefix = self.prefix_tokens
        if tokens.shape[1] != prefix + grid[0] * grid[1]:
            raise RuntimeError("DINO tokens and spatial grid disagree")
        injector = self.injector if inject else None
        prompter = self.prompter if inject else None
        prompted = prompter.layers if prompter is not None else ()
        selected = injector.config.selected_layers if injector is not None else ()
        all_aux = injector is not None and injector.config.aux_mode == "all_selected_mean"
        if actions and (len(actions) != 1 or not set(actions).issubset(selected)):
            raise ValueError("Diagnostics may override one selected Write layer")
        if read_visible and (len(read_visible) != 1 or not set(read_visible).issubset(selected)):
            raise ValueError("Expected visibility for one selected Read layer")
        maps = list(resume_prefix.taps) if resume_prefix is not None else []
        aux_maps = []
        for layer, block in enumerate(layers, start=1):
            if resume_prefix is not None and layer < resume_prefix.layer:
                continue
            if resume_prefix is not None and layer == resume_prefix.layer:
                pass  # Cached tokens already include this block, before its Write.
            elif layer in prompted and layer not in disabled_layers:
                tokens, aux = prompter.apply_block(layer, block, tokens, prefix, layer_kwargs,
                                                   return_aux=return_aux and layer == prompted[-1], observe=observe)
                if aux is not None:
                    aux_maps.append(_patch_map(aux, grid))
            else:
                tokens = block(tokens, **layer_kwargs)
            if layer in selected and layer not in disabled_layers:
                if capture_prefix is not None:
                    capture_prefix(WritePrefix(layer, tokens, tuple(maps), layer_kwargs))
                patches, aux = injector(layer, tokens[:, prefix:], patch_valid=patch_valid,
                                        action=actions.get(layer, "11") if actions else "11",
                                        read_visible=read_visible.get(layer) if read_visible else None,
                                        return_aux=return_aux and (all_aux or layer == selected[-1]),
                                        observe=observe, value_transform=None if value_transforms is None
                                        else value_transforms.get(layer))
                tokens = torch.cat((tokens[:, :prefix], patches), dim=1)
                if aux is not None:
                    aux_maps.append(_patch_map(aux, grid))
            if layer in self.taps:
                maps.append(_patch_map(tokens[:, prefix:], grid))
        final = model.norm(tokens)
        patches = final[:, prefix:]
        aux = None
        if aux_maps:
            aux = tuple(aux_maps) if all_aux else aux_maps[-1]
        return DINOv3Features(
            patch_map=_patch_map(patches, grid), patch_tokens=patches,
            intermediate_maps=tuple(maps), cls_token=final[:, 0], register_tokens=final[:, 1:prefix],
        ), aux


def rein_pyramid(features: DINOv3Features) -> list[Tensor]:
    if len(features.intermediate_maps) != 4:
        raise ValueError("The REIN pixel decoder requires four ordered DINO taps")
    return [feature.float() if scale == 1 else F.interpolate(
        feature.float(), scale_factor=scale, mode="bilinear", align_corners=False
    ) for feature, scale in zip(features.intermediate_maps, (4, 2, 1, 0.5))]


class SCSMask2Former(nn.Module):
    def __init__(self, backbone: SCSBackbone, head: nn.Module, *, num_queries=100, head_dim=256):
        super().__init__()
        self.backbone = backbone
        self.head = head
        self.query_embed = nn.Embedding(num_queries, head_dim)
        self.terminal: TerminalCausalQ | None = None

    def loss(
        self, images: Tensor, labels: Tensor, *, auxiliary_weight: float = 0.1,
        patch_valid: Tensor | None = None,
    ) -> dict[str, Tensor]:
        from mmengine.structures import PixelData
        from mmseg.structures import SegDataSample

        features, aux = self.backbone(images, return_aux=auxiliary_weight != 0,
                                      patch_valid=patch_valid)
        size = images.shape[-2:]
        samples = []
        for label in labels:
            sample = SegDataSample(metainfo={"img_shape": size, "pad_shape": size, "ori_shape": size})
            sample.gt_sem_seg = PixelData(data=label.unsqueeze(0))
            samples.append(sample)
        # The MMCV deformable attention receives float32 input even with DINO autocast.
        with torch.autocast(images.device.type, enabled=False):
            inputs = (rein_pyramid(features), self.query_embed.weight)
            if self.terminal is not None:
                return self._terminal_losses(inputs, samples, features, labels, auxiliary_weight, patch_valid)
            losses = self.head.loss(inputs, samples, {})
            if aux is not None:
                losses["loss_scs_aux"] = auxiliary_weight * scs_auxiliary_loss(aux, labels)
        return losses

    def _terminal_losses(self, inputs, samples, features, labels, auxiliary_weight, patch_valid):
        instances, metas = self.head._seg_data_to_instance_data(samples)
        classes, masks = self.head(inputs, samples)
        losses = self.head.loss_by_feat(classes, masks, instances, metas)
        if auxiliary_weight:
            size = labels.shape[-2:]
            # The dense loss trains the terminal branch while the decoder
            # continues to receive only its original Mask2Former objective.
            with torch.no_grad():
                base = mask2former_semantic_scores(classes[-1], masks[-1], size).clamp_min(1e-6).log()
            delta = self.terminal.log_factor(features, size, patch_valid=patch_valid)
            losses["loss_terminal"] = auxiliary_weight * scs_auxiliary_loss(base + delta, labels)
        return losses


def fuse_terminal_scores(model, scores, features, *, patch_valid=None, observe=None):
    terminal = getattr(model, "terminal", None)
    if terminal is None:
        return scores
    return scores * terminal.log_factor(
        features, scores.shape[-2:], patch_valid=patch_valid, observe=observe,
    ).exp()


def build_scs_segmentor(backbone: SCSBackbone, rein_root: Path, *, recipe=None) -> SCSMask2Former:
    from mmengine.config import Config
    from mmengine.registry import init_default_scope

    head_class = load_rein_mask2former_head(rein_root)
    init_default_scope("mmseg")
    config = Config.fromfile(str(rein_root / "configs/_base_/models/rein_dinov2_mask2former.py"))
    head_config = config.model.decode_head.copy()
    if head_config.pop("type") != head_class.__name__:
        raise ValueError("Unexpected head type in the pinned REIN config")
    head = head_class(**head_config)
    head.init_weights()
    model = SCSMask2Former(backbone, head, num_queries=head_config.num_queries,
                          head_dim=head_config.feat_channels)
    terminal_width = None if recipe is None else recipe.get("terminal_width")
    if terminal_width is not None:
        if backbone.injector is not None or backbone.prompter is not None:
            raise ValueError("Terminal CausalQ requires the unadapted DINO feature path")
        model.terminal = TerminalCausalQ(backbone.backbone.hidden_size, terminal_width,
                                        last_layer=backbone.taps[-1])
    return model
