"""Accelerate supported Qwen3.5 and Qwen3-VL vision towers.

Replace non-overlapping 3D patch convolution with a matrix product.
Cache interpolated positions and rotary factors per image layout.
Keep image boundaries on the host to avoid synchronizing every block
and compile each block to fuse small operations.
"""

from collections import OrderedDict
from itertools import pairwise

import mlx.core as mx

MAX_COMPILED_LAYOUTS = 16  # Limit the number of cached image layouts.


class FastVision:
    def __init__(self, tower):
        self.tower = tower
        self._layouts: OrderedDict[tuple, tuple] = OrderedDict()  # Layout to positions, cosines, sines and blocks.
        embed = tower.patch_embed
        self._patch_weight = embed.proj.weight.reshape(embed.proj.weight.shape[0], -1).T  # (C·T·H·W, hidden)
        self._patch_bias = embed.proj.bias if "bias" in embed.proj else None

    @staticmethod
    def supports(tower) -> bool:
        """Check for supported fused attention head dimensions and absence of DeepStack."""
        attention = tower.blocks[0].attn
        head_dim = attention.qkv.weight.shape[0] // 3 // attention.num_heads
        return head_dim in (64, 80, 128) and not getattr(tower, "deepstack_visual_indexes", None)

    def __call__(self, pixel_values: mx.array, grid_thw: mx.array) -> mx.array:
        grid = tuple(tuple(int(v) for v in row) for row in grid_thw.tolist())
        positions, cos, sin, blocks = self._layout(grid, grid_thw)
        x = self._patches(pixel_values) + positions
        for block in blocks:
            x = block(x, cos, sin)
        return self.tower.merger(x)

    def _patches(self, pixel_values: mx.array) -> mx.array:
        """Flatten each patch in T, H, W, C order to match the convolution weights."""
        embed = self.tower.patch_embed
        x = pixel_values.reshape(-1, embed.in_channels, embed.temporal_patch_size, embed.patch_size, embed.patch_size)
        x = x.moveaxis(1, 4).reshape(x.shape[0], -1) @ self._patch_weight
        return x if self._patch_bias is None else x + self._patch_bias

    def _layout(self, grid: tuple, grid_thw: mx.array) -> tuple:
        if grid in self._layouts:
            self._layouts.move_to_end(grid)
            return self._layouts[grid]
        tower = self.tower
        bounds = [0]
        for frames, height, width in grid:
            for _ in range(frames):
                bounds.append(bounds[-1] + height * width)
        positions = tower.fast_pos_embed_interpolate(grid_thw)
        freqs = tower.rot_pos_emb(grid_thw).reshape(positions.shape[0], -1)
        cos = mx.tile(mx.cos(freqs)[:, None, :], (1, 1, 2))
        sin = mx.tile(mx.sin(freqs)[:, None, :], (1, 1, 2))
        mx.eval(positions, cos, sin)
        bounds = tuple(bounds)
        blocks = [
            mx.compile(lambda x, cos, sin, block=block: _block(block, x, cos, sin, bounds)) for block in tower.blocks
        ]
        self._layouts[grid] = positions, cos, sin, blocks
        if len(self._layouts) > MAX_COMPILED_LAYOUTS:
            self._layouts.popitem(last=False)
        return self._layouts[grid]


def _rotate(x: mx.array, cos: mx.array, sin: mx.array) -> mx.array:
    # Match the reference implementation by rotating in float32 and casting back.
    half = x.shape[-1] // 2
    return (x * cos + mx.concatenate([-x[..., half:], x[..., :half]], axis=-1) * sin).astype(x.dtype)


def _block(block, x: mx.array, cos: mx.array, sin: mx.array, bounds: tuple) -> mx.array:
    attention, n = block.attn, x.shape[0]
    qkv = attention.qkv(block.norm1(x)).reshape(n, 3, attention.num_heads, -1).transpose(1, 0, 2, 3)
    q, k, v = _rotate(qkv[0], cos, sin), _rotate(qkv[1], cos, sin), qkv[2]  # (n, heads, d)
    q, k, v = (t.transpose(1, 0, 2)[None] for t in (q, k, v))  # (1, heads, n, d)
    if len(bounds) == 2:  # One image.
        out = mx.fast.scaled_dot_product_attention(q, k, v, scale=attention.scale)
    else:  # Keep attention within each image.
        out = mx.concatenate(
            [
                mx.fast.scaled_dot_product_attention(q[:, :, a:b], k[:, :, a:b], v[:, :, a:b], scale=attention.scale)
                for a, b in pairwise(bounds)
            ],
            axis=2,
        )
    x = x + attention.proj(out[0].transpose(1, 0, 2).reshape(n, -1))
    return x + block.mlp(block.norm2(x))
