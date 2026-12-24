"""Run one array operation over many sprites at once.

Sprite sheets cut into thousands of frames are slow to check one frame at a time, so frames of
one size are stacked into a tall array with background rows between them.
"""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np

GAP = 8  # empty rows between frames: more than any check reaches (anti-aliasing runs reach 3)


def stacks(arrays: list[np.ndarray], fill) -> Iterator[tuple[list[int], np.ndarray, list[slice]]]:
    """(indexes into arrays, their stack, each one's rows) for every size among the 2-D arrays."""
    sizes: dict[tuple[int, int], list[int]] = {}
    for index, array in enumerate(arrays):
        sizes.setdefault(array.shape, []).append(index)
    for (height, width), members in sizes.items():
        tall = np.full((len(members) * (height + GAP), width), fill, arrays[members[0]].dtype)
        rows = [slice(n * (height + GAP), n * (height + GAP) + height) for n in range(len(members))]
        for index, place in zip(members, rows):
            tall[place] = arrays[index]
        yield members, tall, rows
