"""Load images from data URLs or HTTP(S) and resize for the requested detail."""

import base64
import http.client
import io
import ipaddress
import math
import socket
import ssl
from contextlib import closing
from urllib.parse import urlsplit

from PIL import Image

from ..models.spec import ImagePolicy

MAX_DOWNLOAD_BYTES = 20 * 1024 * 1024
DOWNLOAD_TIMEOUT_SECONDS = 10


class ImageError(ValueError):
    """An image loading failure reported as HTTP 400."""


def load_image(url: str, detail: str, policy: ImagePolicy) -> Image.Image:
    """Load and resize an image. Use JPEG draft decoding to reduce work before resizing."""
    if url.startswith("data:"):
        data = _decode_data_url(url)
    elif url.startswith(("http://", "https://")):
        data = _download(url)
    else:
        raise ImageError("image_url must be a data: URL or an http(s):// URL.")
    try:
        image = Image.open(io.BytesIO(data))
        if image.width * image.height > 40_000_000:
            raise ImageError("Image exceeds 40 megapixels.")
        if image.format == "JPEG":
            width, height = target_size(image.size, detail, policy)
            image.draft("RGB", (width, height))  # Decode at the smallest scale that still meets the target.
        image = image.convert("RGB")
    except Exception as error:  # Pillow exceptions vary by format.
        raise ImageError(f"Could not decode the image: {error}") from error
    return fit_to_detail(image, detail, policy)


def target_size(size: tuple[int, int], detail: str, policy: ImagePolicy) -> tuple[int, int]:
    """Compute the final size for the selected detail policy."""
    width, height = size
    if detail == "high":
        width, height = _scaled((width, height), policy.high_upscale)
    limit = policy.max_pixels[detail]
    if width * height > limit:
        width, height = _scaled((width, height), math.sqrt(limit / (width * height)))
    return width, height


def fit_to_detail(image: Image.Image, detail: str, policy: ImagePolicy) -> Image.Image:
    """Combine high-detail enlargement and the pixel cap into one resize."""
    size = target_size(image.size, detail, policy)
    if size == image.size:
        return image
    # For large reductions, downsample by an integer factor before bicubic interpolation.
    return image.resize(size, Image.Resampling.BICUBIC, reducing_gap=3.0)


def _scaled(size: tuple[int, int], factor: float) -> tuple[int, int]:
    # Round down so the result stays within the pixel budget.
    return max(1, int(size[0] * factor)), max(1, int(size[1] * factor))


def _decode_data_url(url: str) -> bytes:
    header, _, payload = url.partition(",")
    if ";base64" not in header:
        raise ImageError("data: URLs must be base64-encoded.")
    if len(payload) > 4 * ((MAX_DOWNLOAD_BYTES + 2) // 3):
        raise ImageError("Image exceeds 20 MiB.")
    try:
        data = base64.b64decode(payload, validate=True)
    except ValueError as error:
        raise ImageError("The data: URL is not valid base64.") from error
    if len(data) > MAX_DOWNLOAD_BYTES:
        raise ImageError("Image exceeds 20 MiB.")
    return data


def _download(url: str) -> bytes:
    """Connect to a checked public address once, preserving TLS hostname verification."""
    try:
        target = urlsplit(url)
        if not target.hostname or target.username is not None or "%" in target.hostname:
            raise ImageError("Invalid image host.")
        host = target.hostname.encode("idna").decode("ascii")
        tls = target.scheme == "https"
        port = target.port or (443 if tls else 80)
        addresses = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
        if not addresses:
            raise ImageError("Could not resolve image host.")
        for *_, address in addresses:
            ip = ipaddress.ip_address(address[0])
            if not ip.is_global or ip.is_multicast or getattr(ip, "ipv4_mapped", None):
                raise ImageError("Image URLs must resolve to public addresses.")
        # No redirects, proxy environment variables or second lookup of the hostname.
        family, kind, protocol, _, address = addresses[0]
        with closing(http.client.HTTPConnection(host, port, timeout=DOWNLOAD_TIMEOUT_SECONDS)) as connection:
            sock = socket.socket(family, kind, protocol)
            connection.sock = sock
            sock.settimeout(DOWNLOAD_TIMEOUT_SECONDS)
            sock.connect(address)
            if tls:
                connection.sock = ssl.create_default_context().wrap_socket(sock, server_hostname=host)
            path = (target.path or "/") + ("?" + target.query if target.query else "")
            connection.request("GET", path, headers={"User-Agent": "weigh"})
            with connection.getresponse() as response:
                if response.status != 200:
                    raise ImageError("Image host must return HTTP 200 without redirects.")
                data = response.read(MAX_DOWNLOAD_BYTES + 1)
    except ImageError:
        raise
    except (OSError, ValueError, http.client.HTTPException) as error:
        raise ImageError("Could not download image.") from error
    if len(data) > MAX_DOWNLOAD_BYTES:
        raise ImageError("Image exceeds 20 MiB.")
    return data
