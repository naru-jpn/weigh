"""Compare FastVision with mlx-vlm using tiny random weights."""

import mlx.core as mx
import pytest
from mlx_vlm.models.qwen3_5.config import VisionConfig
from mlx_vlm.models.qwen3_5.vision import VisionModel

from weigh.inference.vision import FastVision


@pytest.fixture(scope="module")
def tower():
    mx.random.seed(0)
    config = VisionConfig(
        depth=2,
        hidden_size=128,
        intermediate_size=256,
        out_hidden_size=64,
        num_heads=2,
        patch_size=16,
        spatial_patch_size=16,
        num_position_embeddings=64,
        fullatt_block_indexes=[],
        deepstack_visual_indexes=[],
    )
    model = VisionModel(config)
    mx.eval(model.parameters())
    return model


@pytest.mark.parametrize("grids", [[[1, 4, 6]], [[1, 4, 6], [1, 2, 2]]])  # One image or two different sizes.
def test_same_output_as_mlx_vlm(tower, grids):
    grid = mx.array(grids)
    patches = sum(t * h * w for t, h, w in grids)
    pixels = mx.random.normal((patches, 3 * 2 * 16 * 16))
    expected = tower(pixels, grid)[0]
    fast = FastVision(tower)
    assert FastVision.supports(tower)
    for _ in range(2):  # Exercise the compiled layout on reuse.
        assert mx.allclose(fast(pixels, grid), expected, atol=1e-5).item()
