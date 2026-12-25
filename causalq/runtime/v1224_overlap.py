"""Crop boxes and local overlap slices use half-open y, x coordinates."""

import torch


def second_origin(canvas, origin, size, rng):
    h, w = size
    bounds = [(pos, limit - length - pos) for pos, length, limit in zip(origin, size, canvas)]
    if min(min(pair) for pair in bounds) < 0:
        raise ValueError("Reference lies outside canvas")
    # Try axis-aligned patch strides first. Enumeration covers diagonal and
    # sub-stride offsets when an edge prevents a patch-aligned solution.
    available = [(axis, sign, min(space, size[axis] // 2) // 16)
                 for axis, distances in enumerate(bounds)
                 for sign, space in zip((-1, 1), distances) if min(space, size[axis] // 2) >= 16]
    for _ in range(16 if available else 0):
        axis, sign, count = available[int(rng.integers(len(available)))]
        delta = 16 * int(rng.integers(1, count + 1))
        if delta * 5 >= size[axis]:
            result = list(origin)
            result[axis] += delta * sign
            return tuple(result)
    for stride in (16, 1):
        for dy in range(0, min(max(bounds[0]), h // 2) + 1, stride):
            # Given dy, solve 0.5 <= (h-dy)*(w-dx)/(h*w) <= 0.8.
            low = max(0, w - (4 * h * w) // (5 * (h - dy)))
            dx = ((low + stride - 1) // stride) * stride
            if dx <= max(bounds[1]) and 2 * (h - dy) * (w - dx) >= h * w:
                return tuple(pos + (d if d <= right else -d)
                             for pos, d, (_, right) in zip(origin, (dy, dx), bounds))
    return None


def overlap_regions(first, second, size, flip):
    h, w = size
    y, x = max(first[0], second[0]), max(first[1], second[1])
    height, width = h - abs(first[0] - second[0]), w - abs(first[1] - second[1])
    if min(height, width) <= 0:
        raise ValueError("Disjoint crops")
    regions = []
    for top, left in (first, second):
        i, j = y - top, x - left
        if flip:
            j = w - j - width
        regions.append([i, j, i + height, j + width])
    return regions


def common_valid(labels, regions):
    a, b = (label[i:k, j:l] for label, (i, j, k, l) in zip(labels, regions))
    valid = a.ne(255) & b.ne(255)
    if torch.any(valid & a.ne(b)):
        raise ValueError("Conflicting GTA labels in mapped intersection")
    return valid
