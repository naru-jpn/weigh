"""Check image loading and resizing."""

import base64
import io

import pytest
from PIL import Image

from weigh.inference.images import ImageError, fit_to_detail, load_image, target_size
from weigh.models.spec import ImagePolicy

POLICY = ImagePolicy(
    max_images=8, max_pixels={"low": 100_000, "auto": 400_000, "high": 800_000, "original": 4_000_000}, high_upscale=1.5
)


def data_url(image: Image.Image, fmt: str) -> str:
    buffer = io.BytesIO()
    image.save(buffer, fmt)
    return f"data:image/{fmt.lower()};base64," + base64.b64encode(buffer.getvalue()).decode()


@pytest.mark.parametrize("size", [(3000, 2000), (640, 360), (200, 100)])
@pytest.mark.parametrize("detail", ["low", "auto", "high", "original"])
@pytest.mark.parametrize("fmt", ["JPEG", "PNG"])
def test_final_size_is_the_same_for_every_format(size, detail, fmt):
    image = Image.new("RGB", size, "white")
    loaded = load_image(data_url(image, fmt), detail, POLICY)
    assert loaded.size == target_size(size, detail, POLICY) == fit_to_detail(image, detail, POLICY).size
    assert loaded.mode == "RGB"
    assert loaded.width * loaded.height <= POLICY.max_pixels[detail]


def test_high_enlarges_small_images():
    assert target_size((400, 300), "high", POLICY) == (600, 450)


def test_broken_images_are_rejected():
    with pytest.raises(ImageError):
        load_image("data:image/jpeg;base64," + base64.b64encode(b"not an image").decode(), "auto", POLICY)


def test_block_nonpublic_image_addresses(monkeypatch):
    import socket

    from weigh.inference.images import _download

    for ip in ("127.0.0.1", "::1", "192.168.0.5", "169.254.1.1"):
        monkeypatch.setattr(socket, "getaddrinfo", lambda *a, addr=ip, **k: [(2, 1, 6, "", (addr, 80))])
        with pytest.raises(ImageError, match="public"):
            _download("https://example.invalid/sample")


def test_limit_inline_bytes(monkeypatch):
    from weigh.inference import images

    monkeypatch.setattr(images, "MAX_DOWNLOAD_BYTES", 2)
    with pytest.raises(ImageError, match="exceeds"):
        images._decode_data_url("data:image/png;base64,YWJj")
