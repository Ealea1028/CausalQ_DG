"""Full-band source-only amplitude mixing before normalisation and padding."""

import numpy as np
from PIL import Image
import torch

from .input_stream import input_seed


def mix_rgb(source, donor, strength):
    if source.shape != donor.shape or source.ndim != 3 or source.size(0) != 3 or not 0 <= strength <= 1:
        raise ValueError("Expected two aligned CHW RGB images and a unit strength")
    source = source.float()
    spectrum = torch.fft.fft2(source)
    amplitude = spectrum.abs()
    phase = spectrum / amplitude.clamp_min(1e-8)
    mixed = amplitude.lerp(torch.fft.fft2(donor.float()).abs(), strength)
    raw = torch.fft.ifft2(mixed * phase).real
    clipped = raw.clamp(0, 1)
    return clipped, dict(strength=strength, mean_abs_change=(clipped - source).abs().mean().item(),
                         clipped_fraction=((raw < 0) | (raw > 1)).float().mean().item())


def fourier_view(bgr, pairs, position, seed, cursor):
    if len(pairs) < 2:
        raise ValueError("Need a different GTA train donor")
    sid = pairs[position].sample_id
    rng = np.random.default_rng(input_seed(seed, cursor, sid, "donor"))
    index = int(rng.integers(len(pairs) - 1))
    donor = pairs[index + int(index >= position)]
    if donor.sample_id == sid:
        raise ValueError("Duplicate source ID")
    strength = float(np.random.default_rng(input_seed(seed, cursor, sid, "strength")).uniform(.10, .35))
    h, w = bgr.shape[:2]
    with Image.open(donor.image) as image:
        size = list(image.size)
        resized = image.convert("RGB").resize((w, h), Image.Resampling.BILINEAR)
    source = torch.from_numpy(bgr[:, :, ::-1].copy()).permute(2, 0, 1).float() / 255
    other = torch.from_numpy(np.array(resized)).permute(2, 0, 1).float() / 255
    mixed, trace = mix_rgb(source, other, strength)
    trace.update(donor=donor.sample_id, donor_wh=size, resize_wh=[w, h], interpolation="bilinear")
    return mixed, trace
