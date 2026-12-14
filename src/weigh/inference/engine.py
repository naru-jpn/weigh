"""Run MLX inference with a shared prefix and length-aware question batches.

Cache the shared image and text state before the language model head.
Branch from this state for each question. Read option logits at the
last unpadded position and apply calibration. Integer questions continue
with constrained greedy decoding instead.
"""

import copy
import hashlib
import threading
from collections import OrderedDict
from dataclasses import dataclass
from typing import ClassVar

import mlx.core as mx
from mlx import nn
from mlx.utils import tree_map, tree_unflatten
from mlx_lm.tuner.lora import LoRALinear
from mlx_lm.tuner.utils import linear_to_lora_layers
from mlx_vlm import load
from mlx_vlm.models.base import InputEmbeddingsFeatures
from mlx_vlm.models.cache import KVCache
from mlx_vlm.utils import prepare_inputs
from PIL import Image

from ..models.spec import ModelSpec
from ..types import Context, Question, Reading
from .batching import MAX_BATCH, plan_batches
from .integer import COMMA, MAX_DIGITS, MINUS, STOP, IntegerState
from .prompter import Prompter
from .vision import FastVision

PREFIX_CACHE_SIZE = 4  # Each retained prefix can occupy tens of megabytes.
DECODER_BITS = 8

__all__ = [
    "COMMA",
    "MAX_BATCH",
    "MAX_DIGITS",
    "MINUS",
    "STOP",
    "Context",
    "DecisionEngine",
    "DigitTokens",
    "IntegerState",
    "Prompter",
    "Question",
    "Reading",
    "add_lora",
    "fuse_lora",
    "plan_batches",
    "repeat_cache",
]


class DecisionEngine:
    def __init__(self, spec: ModelSpec):
        self.spec = spec
        mx.set_cache_limit(1024**3)  # Limit memory retained between requests.
        self.model, processor = load(spec.base_model)
        if spec.adapter:
            fuse_lora(self.model, spec)
        # On M2, these matrix products run faster in fp16 than bf16.
        self.model.update(
            tree_map(lambda a: a.astype(mx.float16) if a.dtype == mx.bfloat16 else a, self.model.parameters())
        )
        mx.eval(self.model.parameters())
        self.model.eval()
        # Single-token decoding is bandwidth-bound, so use an 8-bit copy for integer steps.
        # Keep compute-bound prefix and question batches in fp16.
        self.decoder = quantized_copy(self.model.language_model, DECODER_BITS)
        tower = self.model.vision_tower
        self.vision = FastVision(tower) if FastVision.supports(tower) else None
        self.prompter = Prompter(processor)
        self.label_ids = mx.array(self.prompter.label_ids)
        self.digits = DigitTokens(self.prompter.tokenizer)
        self._lock = threading.Lock()  # Serialize GPU work.
        self._prefixes: OrderedDict[str, Prefix] = OrderedDict()

    def warm_up(self) -> None:
        """Warm up image encoding, question batches and integer decoding."""
        image = Image.new("RGB", (224, 224), "white")
        questions = [
            Question("predicate", "Is it blank?"),
            Question("choice", "Which?", ("a", "b", "c")),
            Question("integer", "How many?"),
        ]
        self.score(Context("warm up", (image,)), questions)
        self._prefixes.clear()

    def decide(self, context: Context, questions: list[Question]) -> tuple[list[list[float] | Reading], int, int]:
        """Return calibrated probabilities or integer readings, total input tokens and reused tokens."""
        logits, input_tokens, cached_tokens = self.score(context, questions)
        calibrated = [
            z if isinstance(z, Reading) else self.spec.calibration.apply(q.kind, z) for q, z in zip(questions, logits)
        ]
        return calibrated, input_tokens, cached_tokens

    def score(self, context: Context, questions: list[Question]) -> tuple[list[list[float] | Reading], int, int]:
        """Return raw logits or readings and the same token counts as decide for calibration."""
        tokenizer = self.prompter.tokenizer
        suffixes = [tokenizer.encode(self.prompter.suffix(q), add_special_tokens=False) for q in questions]
        results: list = [None] * len(questions)
        readers = []  # Index, question, initial logits, cache and next position.
        with self._lock:
            prefix, reused = self._prefill(context)
            for group in plan_batches([len(s) for s in suffixes], [q.kind == "integer" for q in questions]):
                width = max(len(suffixes[i]) for i in group)
                ids = mx.array([suffixes[i] + [0] * (width - len(suffixes[i])) for i in group])
                branch = repeat_cache(prefix.cache, len(group))
                out = self.model.language_model(
                    ids, cache=branch, rope_deltas=prefix.rope_deltas, skip_logits=True, return_hidden=True
                )
                hidden = out.hidden_states[-1][mx.arange(len(group)), mx.array([len(suffixes[i]) - 1 for i in group])]
                logits = self.model.language_model.model.embed_tokens.as_linear(hidden)
                labels = []
                for row, i in enumerate(group):
                    question = questions[i]
                    if question.kind == "integer":
                        position = prefix.tokens + len(suffixes[i]) + prefix.delta
                        readers.append((i, question, logits[row], take_row(branch, row), position))
                    else:
                        labels.append((i, logits[row, self.label_ids[: len(self.prompter.options(question))]]))
                values = mx.concatenate([z for _, z in labels]).astype(mx.float32).tolist() if labels else []
                for i, z in labels:
                    results[i], values = values[: z.size], values[z.size :]
            if readers:
                for (i, *_), reading in zip(readers, self._read_integers([r[1:] for r in readers])):
                    results[i] = reading
        return results, prefix.tokens + sum(map(len, suffixes)), prefix.tokens if reused else 0

    def _read_integers(self, readers: list) -> list[Reading]:
        """Greedily select valid digits, optional sign, separators and termination."""
        questions = [r[0] for r in readers]
        logits = mx.stack([r[1] for r in readers])
        cache = stack_rows([r[2] for r in readers])
        positions = [r[3] for r in readers]
        states = [IntegerState(q.minimum, q.maximum) for q in questions]
        confidence, tokens = [1.0] * len(readers), [0] * len(readers)
        done: list[Reading | None] = [None] * len(readers)
        while True:
            probs = mx.softmax(logits.astype(mx.float32), axis=-1)[:, self.digits.ids].tolist()
            feed = []
            for row, state in enumerate(states):
                if done[row] is not None:
                    feed.append(self.digits.token_for("0"))
                    continue
                masses = self.digits.masses(probs[row])
                options = {action: masses[action] for action in state.allowed()}
                action = max(options, key=options.get)
                if action != COMMA:
                    values = {a: m for a, m in options.items() if a != COMMA}
                    total = sum(values.values())
                    confidence[row] *= values[action] / total if total > 0 else 1 / len(values)
                if action == STOP:
                    done[row] = Reading(state.value(), confidence[row], tokens[row])
                    feed.append(self.digits.token_for("0"))
                    continue
                states[row] = state.push(action)
                tokens[row] += 1
                feed.append(self.digits.token_for(action))
            if all(d is not None for d in done):
                return done
            position_ids = mx.broadcast_to(mx.array(positions)[None, :, None], (3, len(readers), 1))
            out = self.decoder(mx.array(feed)[:, None], cache=cache, position_ids=position_ids)
            logits = getattr(out, "logits", out)[:, -1]
            positions = [p + 1 for p in positions]

    def _prefill(self, context: Context) -> tuple["Prefix", bool]:
        """Return the processed prefix and whether it came from the cache."""
        prompt = self.prompter.prefix(context)
        key = prefix_key(prompt, context.images)
        if key in self._prefixes:
            self._prefixes.move_to_end(key)
            return self._prefixes[key], True
        processor = self.prompter.processor
        inputs = prepare_inputs(processor, images=list(context.images) or None, prompts=[prompt])
        ids, pixels, mask = inputs["input_ids"], inputs.get("pixel_values"), inputs.get("attention_mask")
        extra = {k: v for k, v in inputs.items() if k not in ("input_ids", "pixel_values", "attention_mask")}
        features = self._embed(ids, pixels, mask, extra)
        cache = self.model.language_model.make_cache()
        self.model.language_model(
            ids, mask=mask, cache=cache, pixel_values=pixels, skip_logits=True, **{**extra, **features.to_dict()}
        )
        mx.eval([c.state for c in cache])
        self._prefixes[key] = Prefix(cache, int(ids.shape[1]), features.rope_deltas)
        if len(self._prefixes) > PREFIX_CACHE_SIZE:
            self._prefixes.popitem(last=False)
        return self._prefixes[key], False

    def _embed(self, ids, pixels, mask, extra):
        """Insert vision encoder features at image positions in the input embeddings."""
        if pixels is None or self.vision is None:
            return self.model.get_input_embeddings(ids, pixels, mask=mask, **extra)
        model, language = self.model, self.model.language_model
        grid = extra["image_grid_thw"]
        hidden = self.vision(pixels.astype(model.vision_tower.patch_embed.proj.weight.dtype), grid)
        embeds, _ = model.merge_input_ids_with_image_features(
            hidden,
            language.model.embed_tokens(ids),
            ids,
            model.config.image_token_index,
            model.config.video_token_index,
        )
        position_ids, rope_deltas = language.get_rope_index(ids, grid, None, mask)
        return InputEmbeddingsFeatures(inputs_embeds=embeds, position_ids=position_ids, rope_deltas=rope_deltas)


# Cache operations


@dataclass(frozen=True)
class Prefix:
    """Cached prefix state with image position offsets in rope_deltas."""

    cache: list
    tokens: int
    rope_deltas: mx.array

    @property
    def delta(self) -> int:
        return int(self.rope_deltas.reshape(-1)[0].item())


def prefix_key(prompt: str, images) -> str:
    digest = hashlib.blake2b(prompt.encode(), digest_size=16)
    for image in images:
        digest.update(f"{image.mode}{image.size}".encode())
        digest.update(image.tobytes())
    return digest.hexdigest()


def repeat_cache(cache: list, count: int) -> list:
    """Copy the prefix across count rows without mutating the original."""
    copies = []
    for entry in cache:
        clone = copy.copy(entry)
        if isinstance(entry, KVCache):
            clone.keys = mx.repeat(entry.keys[..., : entry.offset, :], count, axis=0)
            clone.values = mx.repeat(entry.values[..., : entry.offset, :], count, axis=0)
        else:
            clone.cache = [None if a is None else mx.repeat(a, count, axis=0) for a in entry.cache]
        copies.append(clone)
    return copies


def take_row(cache: list, row: int) -> list:
    """Extract a single row from a batched cache."""
    rows = []
    for entry in cache:
        clone = copy.copy(entry)
        if isinstance(entry, KVCache):
            clone.keys = entry.keys[row : row + 1, :, : entry.offset]
            clone.values = entry.values[row : row + 1, :, : entry.offset]
        else:
            clone.cache = [None if a is None else a[row : row + 1] for a in entry.cache]
        rows.append(clone)
    return rows


def stack_rows(rows: list[list]) -> list:
    """Stack individual rows and right-pad unequal full-attention caches."""
    stacked = []
    for entries in zip(*rows):
        if isinstance(entries[0], KVCache):
            stacked.append(PaddedKVCache(entries))
        else:
            clone = copy.copy(entries[0])
            clone.cache = [
                None if a is None else mx.concatenate([e.cache[k] for e in entries])
                for k, a in enumerate(entries[0].cache)
            ]
            stacked.append(clone)
    return stacked


class PaddedKVCache(KVCache):
    """Batched key/value cache for single-token decoding with unequal row lengths."""

    def __init__(self, rows):
        width = max(r.offset for r in rows)
        pad = lambda a, n: mx.pad(a[..., :n, :], [(0, 0), (0, 0), (0, width - n), (0, 0)])
        self.keys = mx.concatenate([pad(r.keys, r.offset) for r in rows])
        self.values = mx.concatenate([pad(r.values, r.offset) for r in rows])
        self.offset = width
        self.visible = mx.array([[i < r.offset for i in range(width)] for r in rows])

    def update_and_fetch(self, keys, values):
        self.keys = mx.concatenate([self.keys, keys], axis=2)
        self.values = mx.concatenate([self.values, values], axis=2)
        self.visible = mx.concatenate([self.visible, mx.ones((keys.shape[0], keys.shape[2]), dtype=mx.bool_)], axis=1)
        self.offset += keys.shape[2]
        return self.keys, self.values

    def make_mask(self, n, **_):
        assert n == 1, "PaddedKVCache requires single-token decoding"
        return mx.concatenate([self.visible, mx.ones((self.visible.shape[0], 1), dtype=mx.bool_)], axis=1)[
            :, None, None
        ]


# Integer tokens, quantization and LoRA


class DigitTokens:
    """Group equivalent tokens, including full-width digits and commas."""

    VARIANTS: ClassVar = {
        **{str(d): [str(d), chr(0xFF10 + d)] for d in range(10)},
        COMMA: [",", "，"],
        MINUS: ["-", " -"],
    }

    def __init__(self, tokenizer):
        self.ids, self._groups, self._feed = [], {}, {}
        for action, texts in self.VARIANTS.items():
            for text in texts:
                encoded = tokenizer.encode(text, add_special_tokens=False)
                if len(encoded) == 1 and encoded[0] not in self.ids:
                    self._groups.setdefault(action, []).append(len(self.ids))
                    self.ids.append(encoded[0])
                    self._feed.setdefault(action, encoded[0])
        self.ids = mx.array(self.ids)

    def masses(self, probs: list[float]) -> dict[str, float]:
        masses = {action: sum(probs[i] for i in idx) for action, idx in self._groups.items()}
        masses[STOP] = max(0.0, 1.0 - sum(masses.values()))
        return masses

    def token_for(self, action: str) -> int:
        return self._feed[action]


def quantized_copy(language_model, bits: int):
    """Quantize block linear layers and share all other weights with the original model."""
    copy_ = type(language_model)(language_model.args, language_model.config)
    already = {
        path: (m.bits, m.group_size)
        for path, m in language_model.named_modules()
        if isinstance(m, (nn.QuantizedLinear, nn.QuantizedEmbedding))
    }
    nn.quantize(
        copy_,
        class_predicate=lambda path, m: path in already and {"bits": already[path][0], "group_size": already[path][1]},
    )
    copy_.update(language_model.parameters())
    nn.quantize(
        copy_,
        group_size=64,
        bits=bits,
        class_predicate=lambda path, m: (
            isinstance(m, nn.Linear) and ".layers." in f".{path}" and m.weight.shape[-1] % 64 == 0
        ),
    )
    mx.eval(copy_.parameters())
    copy_.eval()
    return copy_


def add_lora(model, spec: ModelSpec) -> None:
    """Adapt attention, MLP and Gated DeltaNet projections in the language model only."""
    model.freeze()
    first = model.layers[0]
    keys = sorted({n for n, m in first.named_modules() if isinstance(m, (nn.Linear, nn.QuantizedLinear))})
    linear_to_lora_layers(
        model, len(model.layers), {"rank": spec.lora_rank, "scale": spec.lora_scale, "dropout": 0.0, "keys": keys}
    )


def fuse_lora(model, spec: ModelSpec) -> None:
    """Fuse the adapter into dequantized weights once at inference startup."""
    add_lora(model, spec)
    model.load_weights(str(spec.adapter), strict=False)
    fused = [(n, m.fuse(dequantize=True)) for n, m in model.named_modules() if isinstance(m, LoRALinear)]
    model.update_modules(tree_unflatten(fused))
    mx.eval(model.parameters())
