"""Shared API and inference types with no MLX dependency."""

from dataclasses import dataclass
from typing import Literal

from PIL import Image


@dataclass(frozen=True)
class Question:
    kind: Literal["predicate", "choice", "score", "integer"]
    instructions: str
    options: tuple[str, ...] = ()  # Predicate labels are implicit. Integers have no options.
    minimum: int | None = None  # Inclusive integer bounds.
    maximum: int | None = None


@dataclass(frozen=True)
class Reading:
    """Integer reading with the product of conditional decoding probabilities."""

    value: int
    confidence: float
    tokens: int  # Generated token count.


@dataclass(frozen=True)
class Context:
    text: str
    images: tuple[Image.Image, ...] = ()
