"""Plan batches without importing MLX."""

import math

MAX_BATCH = 16  # Each row needs a copy of the prefix cache.
# Estimated call overhead and cost per padded token in milliseconds on an M2.
CALL_COST, TOKEN_COST = 13.0, 0.45


def plan_batches(lengths: list[int], fixed: list[bool]) -> list[list[int]]:
    """Group similar lengths to minimize estimated call and padding costs.

    Integer rows continue decoding from their cache, so they must span the full batch width.
    """
    order = sorted(range(len(lengths)), key=lambda i: (lengths[i], fixed[i]))
    best, cut = [0.0] + [math.inf] * len(order), [0] * (len(order) + 1)
    for end in range(1, len(order) + 1):
        width = lengths[order[end - 1]]
        for start in range(max(0, end - MAX_BATCH), end):
            if any(fixed[i] and lengths[i] != width for i in order[start:end]):
                continue
            cost = best[start] + CALL_COST + TOKEN_COST * (end - start) * width
            if cost < best[end]:
                best[end], cut[end] = cost, start
    groups, end = [], len(order)
    while end:
        groups.append(order[cut[end] : end])
        end = cut[end]
    return groups[::-1]
