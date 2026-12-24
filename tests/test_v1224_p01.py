import torch
import pytest

from causalq.models.dinov2_wrapper import DINOv2Backbone, DinoVisionTransformer
from causalq.models.scs import SCSConfig
from causalq.models.scs_segmentor import SCSBackbone
from tools.run_v1224_p01 import utility


@pytest.mark.parametrize("shape", [(64, 64), (64, 96)])
def test_independent_key_value_and_replay(shape):
    torch.manual_seed(17)
    native = DINOv2Backbone(DinoVisionTransformer(dim=16, depth=4, heads=2, img_size=64),
                            intermediate_indices=(0, 1, 2, 3))
    model = SCSBackbone(native, SCSConfig(16, 8, 3, 2, 2, (2, 4)), taps=(1, 2, 3, 4)).eval()
    inject = model.injector
    image = torch.randn(1, 3, *shape)
    for bridge in inject.bridges.values():
        torch.nn.init.normal_(bridge.up.weight)
    caches = {}
    valid = torch.ones(1, shape[0]*shape[1]//256, dtype=torch.bool)
    valid[:, -1] = False
    full, _ = model(image, patch_valid=valid, capture_prefix=lambda p: caches.update({p.layer: p}))
    for layer, prefix in caches.items():
        patch = prefix.tokens[:, 1:]
        bridge = inject.bridges[str(layer)]
        z = bridge.latent_norm(bridge.down(bridge.input_norm(patch)))
        q = inject.query_bank.flatten(0, 1)[None]
        read = inject.read(inject.query_norm(q), z, z, key_padding_mask=~valid, need_weights=False)[0]
        memories = [inject.memory_norm(q), inject.memory_norm(q + read)]
        for action in ("off", "00", "01", "10", "11"):
            actual = inject(layer, patch, action=action, patch_valid=valid)[0]
            expected = patch
            if action != "off":
                k, v = (memories[int(bit)] for bit in action)
                d = bridge.up(inject.write(z, k, v, need_weights=False)[0])
                expected = patch + d.masked_fill(~valid[:, :, None], 0)
            torch.testing.assert_close(actual, expected)
            args = dict(actions={layer: action}, patch_valid=valid)
            direct = model(image, **args)[0]
            replay = model(image, resume_prefix=prefix, **args)[0]
            torch.testing.assert_close(replay.intermediate_maps, direct.intermediate_maps)
            torch.testing.assert_close(replay.cls_token, direct.cls_token)
            if action == "11":
                torch.testing.assert_close(full.intermediate_maps, replay.intermediate_maps)
            if action == "off":
                legacy = model(image, disabled_layers=(layer,), patch_valid=valid)[0]
                torch.testing.assert_close(legacy.intermediate_maps, replay.intermediate_maps)


def test_signed_decomposition():
    u = utility({"off": 5, "00": 4, "10": 2, "01": 3, "11": 2})
    assert u == dict(static=1, read=2, key=2, value=1, interaction=-1)
