import torch

from causalq.models.scs import SCSConfig, SCSInjector
from causalq.runtime.v1224_slots import replace_slots


def test_slot_exchange_preserves_keys_and_denominator():
    model = SCSInjector(SCSConfig(8, 4, 3, 2, 2, (1,)))
    torch.nn.init.normal_(model.bridges["1"].up.weight)
    patches = torch.randn(1, 6, 8)
    seen = []

    def observe(layer, memory, weights, scores, query):
        seen.append((memory, weights))

    base = model(1, patches, observe=observe)[0]
    same = model(1, patches, observe=observe, value_transform=lambda m: replace_slots(m, 1, m, 1))[0]
    removed = model(1, patches, observe=observe, value_transform=lambda m: replace_slots(m, 1, None, 1))[0]
    torch.testing.assert_close(base, same)
    assert not torch.equal(base, removed)
    torch.testing.assert_close(seen[0], seen[2], atol=0, rtol=0)
    original = seen[0][0]
    swapped = replace_slots(original, 1, original, 2)
    torch.testing.assert_close(swapped[:, 2:4], original[:, 4:6])
    torch.testing.assert_close(swapped[:, :2], original[:, :2])
    torch.testing.assert_close(swapped[:, 4:], original[:, 4:])
