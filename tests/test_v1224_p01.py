import torch
import pytest

from causalq.models.dinov2_wrapper import DINOv2Backbone, DinoVisionTransformer
from causalq.models.scs import SCSConfig
from causalq.models.scs_segmentor import SCSBackbone
from tools.accept_v1224_p01 import check_utility, class_counts
from tools.run_v1224_p01 import PROJECT_ROOT, batch_ids, metrics, read_json, release_ids, utility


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


def test_release_links_locked_smoke_to_fixed_sixteen():
    recipe = read_json(PROJECT_ROOT / "configs/v1224/p01_16.json")
    smoke = read_json(PROJECT_ROOT / "docs/causalq_v1224/p01_smoke_acceptance.json")
    assert len(release_ids(recipe, smoke)) == 16
    with pytest.raises(ValueError, match="accepted"):
        release_ids(recipe, dict(smoke, accepted=False))
    recipe["sample_ids"].reverse()
    with pytest.raises(ValueError, match="16-image"):
        release_ids(recipe, smoke)


def test_local_recount_and_signed_utility_reject_corrupt_results():
    result = metrics(torch.randn(1, 19, 2, 2), torch.tensor([[1, 2], [1, 255]]))
    assert class_counts(result, "full")[1:3] == (2, 1)
    with pytest.raises(ValueError, match="pixel"):
        class_counts(dict(result, valid_pixels=4), "full")
    ce = {"off": 5, "00": 4, "10": 2, "01": 3, "11": 2}
    actions = {key: {"full": {"ce": value}} for key, value in ce.items()}
    assert check_utility(actions, "full", utility(ce))["interaction"] == -1
    with pytest.raises(ValueError, match="decomposition"):
        check_utility(actions, "full", dict(utility(ce), interaction=1))


def test_release_uses_all_six_accepted_runs_and_disjoint_batches():
    recipe = read_json(PROJECT_ROOT / "configs/v1224/p01_16.json")
    release = read_json(PROJECT_ROOT / "configs/v1224/p01_128.json")
    previous = read_json(PROJECT_ROOT / "docs/causalq_v1224/p01_16_acceptance.json")
    ids = batch_ids(release, recipe, previous)
    assert len(ids) == 128 and not set(ids[:16]).intersection(ids[16:])
    previous["records"].popitem()
    with pytest.raises(ValueError, match="complete"):
        batch_ids(release, recipe, previous)


@torch.no_grad()
def test_t2_t3_replay_with_native_taps_and_partial_labels():
    from causalq.models.scs_segmentor import SCSMask2Former
    from causalq.runtime.v1224_context import read_context
    from causalq.runtime.v1224_slots import capture_memory, slot_effects
    from causalq.runtime.v1224_fixed import action_losses
    from causalq.runtime.scs_diagnostics import semantic_scores

    class Head(torch.nn.Module):
        def predict(self, inputs, meta, options):
            maps, _ = inputs
            scores = torch.nn.functional.interpolate(maps[-1], size=meta[0]["img_shape"])
            return scores[:, :19]

    native = DINOv2Backbone(DinoVisionTransformer(dim=24, depth=24, heads=2, img_size=64),
                            intermediate_indices=())
    backbone = SCSBackbone(native, SCSConfig(24, 8, 19, 2, 2))
    for bridge in backbone.injector.bridges.values():
        torch.nn.init.normal_(bridge.up.weight)
    model = SCSMask2Former(backbone, Head()).eval()
    image = torch.randn(1, 3, 64, 64)
    label = torch.zeros(64, 64, dtype=torch.long)
    label[:32] = 1
    label[0] = 255
    prefixes = {}
    full, memory = capture_memory(model, image, capture_prefix=lambda p: prefixes.update({p.layer: p}))
    losses = action_losses(model, image, label)
    for action in ("off", "00", "11"):
        direct = semantic_scores(model, image, actions={20: action})
        expected = torch.nn.functional.cross_entropy(direct, label[None], ignore_index=255)
        assert losses[action] == pytest.approx(float(expected), abs=1e-6)
    context = read_context(model, image, label, "sample", prefixes, full)
    assert context["skipped"]["missing_class"] == 17
    assert len(context["classes"][1]["layers"][20]) == 6
    views = {"P": (image + 0.1, {}), "F": (image.flip(-1), {})}
    comparison = slot_effects(model, image, label, views, prefixes, full, memory)
    assert set(comparison["control_vs_full"]) == {20, 24}
    slots = comparison["classes"]
    for cls in (0, 1):
        for layer in (20, 24):
            effects = slots[cls]["layers"][layer]
            assert set(effects) == {"P", "F", "zero", "self", "other"}
            assert all(group["own_abs"] == 0 for group in effects["self"].values())
            assert sum(g["pixels"] for g in effects["zero"].values()) == slots[cls]["pixels"]
