"""Train LoRA adapters on shared-input JSONL records."""

import argparse
import gc
import json
import math
import random
import time
from pathlib import Path

from PIL import Image

from ..api import parse_question
from ..inference.prompter import Prompter
from ..models.registry import require_writable_model, resolve_model_dir, validate_name
from ..models.spec import ModelSpec
from ..models.storage import staged_file, write_config
from ..types import Context
from .calibrate import calibrate
from .dataset import DETAIL_CHOICES, Record, load_many, open_images

SHORT_PREFIX = 16  # Inline short text prefixes in each question row.
MAX_RECOVERIES = 5  # Limit retries after interrupted GPU work.


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--data", type=Path, nargs="+", required=True, help="One or more training JSONL files")
    parser.add_argument("--out", type=Path, required=True, help="Output model directory or adapter .safetensors path")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--model", help="Built-in or user model name")
    selection.add_argument("--base", type=Path, help="Directory containing weigh.json")
    parser.add_argument(
        "--name", default=None, help="Model ID in weigh.json (defaults to the directory name for new models)"
    )
    parser.add_argument("--init", type=Path, default=None, help="Initial adapter file (defaults to the base adapter)")
    parser.add_argument(
        "--scratch", action="store_true", help="Start a fresh adapter, ignoring inherited weights and --init"
    )
    parser.add_argument(
        "--calib-data", type=Path, nargs="+", default=None, help="Calibrate after training using separate JSONL files"
    )
    parser.add_argument("--calib-limit", type=int, default=None, help="Maximum calibration records per source")
    parser.add_argument(
        "--detail",
        choices=DETAIL_CHOICES,
        default="auto",
        help="Image resizing policy (default: auto, none skips resizing)",
    )
    parser.add_argument(
        "--lr", type=float, default=2e-5, help="Initial learning rate with cosine decay (default: 2e-5)"
    )
    parser.add_argument("--epochs", type=int, default=1, help="Number of epochs (default: 1)")
    parser.add_argument("--multires", action="store_true", help="Use high image detail on alternating steps")
    parser.add_argument("--seed", type=int, default=1, help="Random seed for shuffling records (default: 1)")
    parser.add_argument(
        "--checkpoint-every", type=int, default=100, help="Save a checkpoint every N steps (default: 100)"
    )
    parser.add_argument("--resume", action="store_true", help="Resume from the checkpoint in the output directory")


def prepare_output_dir(out: Path, base_dir: Path, name: str | None = None) -> tuple[Path, Path, ModelSpec]:
    """Prepare the output directory, adapter path and model specification."""
    if out.suffix == ".safetensors":
        out_dir, adapter_path = out.parent, out
    else:
        out_dir, adapter_path = out, out / "adapter.safetensors"
    require_writable_model(out_dir)
    config_path = out_dir / "weigh.json"
    ModelSpec.load(base_dir)
    if not config_path.is_file():
        validate_name(name or out_dir.name, out_dir)
        config = json.loads((base_dir / "weigh.json").read_text(encoding="utf-8"))
        out_dir.mkdir(parents=True, exist_ok=True)
        config["name"] = name or out_dir.name
        config["adapter"] = adapter_path.name
        write_config(config_path, config)
    else:
        config = json.loads(config_path.read_text(encoding="utf-8"))
        ModelSpec.from_config(config, out_dir)
        validate_name(name or config["name"], out_dir)
        changed = False
        if name and config.get("name") != name:
            config["name"] = name
            changed = True
        if config.get("adapter") != adapter_path.name:
            config["adapter"] = adapter_path.name
            changed = True
        if changed:
            write_config(config_path, config)
    return out_dir, adapter_path, ModelSpec.load(out_dir)


def resolve_init_adapter(base_dir: Path, init: Path | None, scratch: bool) -> Path | None:
    """Resolve the starting adapter, inheriting the base adapter by default."""
    if scratch:
        return None
    if init is not None:
        return init
    base_spec = ModelSpec.load(base_dir)
    if base_spec.adapter:
        if not base_spec.adapter.is_file():
            raise FileNotFoundError(f"Missing adapter: {base_spec.adapter}. Use --scratch to start from base weights.")
        return base_spec.adapter
    return None


def run(args: argparse.Namespace) -> None:
    if args.epochs <= 0 or args.checkpoint_every <= 0 or not math.isfinite(args.lr) or args.lr <= 0:
        raise ValueError("Epochs, learning rate and checkpoint interval must be positive")
    import mlx.core as mx
    import mlx.optimizers as optim
    from mlx import nn
    from mlx.utils import tree_flatten
    from mlx_vlm import load

    from ..inference.engine import add_lora

    mx.set_cache_limit(2 * 1024**3)
    base_dir = resolve_model_dir(args.base, name=args.model)
    out_dir, adapter_path, spec = prepare_output_dir(args.out, base_dir, args.name)
    init_adapter = resolve_init_adapter(base_dir, args.init, args.scratch)

    model, processor = load(spec.base_model)
    prompter = Prompter(processor)
    add_lora(model, spec)
    if init_adapter:
        model.load_weights(str(init_adapter), strict=False)
    model.train()  # Use the differentiable Gated DeltaNet path.
    trainable = sum(v.size for _, v in tree_flatten(model.trainable_parameters()))

    rng = random.Random(args.seed)
    base_records = load_many(args.data)
    if not base_records:
        raise SystemExit("No training records found. Check the JSONL files.")
    records: list[Record] = []
    for _ in range(args.epochs):
        epoch_records = list(base_records)
        rng.shuffle(epoch_records)
        records.extend(epoch_records)

    print(
        f"model={spec.name} base={spec.base_model} trainable={trainable / 1e6:.1f}M records={len(base_records)} "
        f"epochs={args.epochs} steps={len(records)} lr={args.lr} init={init_adapter}",
        flush=True,
    )

    schedule_lr = optim.cosine_decay(args.lr, len(records))
    optimizer = optim.AdamW(learning_rate=schedule_lr, weight_decay=0.0)
    step = nn.value_and_grad(model, _loss)
    label_ids = mx.array(prompter.label_ids)

    checkpoint = Checkpoint(out_dir / "checkpoint")
    resumed = checkpoint.meta() if args.resume else None
    if args.resume and resumed is None:
        raise SystemExit(f"No checkpoint found in {checkpoint.directory}. Start without --resume.")

    started, running, recoveries = time.perf_counter(), 0.0, 0
    if resumed:
        n = checkpoint.load(model, optimizer, rng)
        print(f"resumed at step {n}", flush=True)
    else:
        n = 0
        checkpoint.save(n, model, optimizer, rng)

    while n < len(records):
        record = records[n]
        try:
            step_detail = "high" if (args.multires and n % 2 == 1) else args.detail
            images = open_images(record.images, policy=spec.images, detail=step_detail)
            batch = _batch(prompter, record.context, images, record.questions, record.golds)
            loss, grads = step(model, *batch, label_ids)
            grads, _ = optim.clip_grad_norm(grads, max_norm=1.0)
            optimizer.update(model, grads)
            mx.eval(model.trainable_parameters(), optimizer.state, loss)
        except RuntimeError as error:
            if "Command buffer execution failed" not in str(error) or recoveries >= MAX_RECOVERIES:
                raise
            recoveries += 1
            mx.clear_cache()
            n = checkpoint.load(model, optimizer, rng)
            print(
                f"GPU execution interrupted ({error}). Retrying from step {n} (attempt {recoveries}).",
                flush=True,
            )
            running = 0.0
            continue

        value = loss.item()
        n += 1
        running += value
        if n % 25 == 0:
            print(f"step {n}/{len(records)} loss {running / 25:.3f} {time.perf_counter() - started:.0f}s", flush=True)
            running = 0.0
        if n % args.checkpoint_every == 0 and n < len(records):
            checkpoint.save(n, model, optimizer, rng)

    with staged_file(adapter_path) as tmp:
        mx.save_safetensors(str(tmp), dict(tree_flatten(model.trainable_parameters())))
    checkpoint.clear()
    print(
        f"saved {adapter_path} ({time.perf_counter() - started:.0f}s, peak {mx.get_peak_memory() / 1e9:.1f}GB)",
        flush=True,
    )

    if args.calib_data:
        del model, optimizer, step, label_ids
        gc.collect()
        mx.clear_cache()
        print("running calibration...", flush=True)
        calibrate(out_dir, args.calib_data, limit=args.calib_limit, detail=args.detail)
    else:
        print(
            f"warning: calibration skipped (--calib-data not provided). "
            f"Run: uv run weigh calibrate --data <calib.jsonl> --model-dir {out_dir}",
            flush=True,
        )


class Checkpoint:
    """Persist the adapter, AdamW state, random state and step number."""

    def __init__(self, directory: Path):
        self.directory = directory

    def meta(self) -> dict | None:
        path = self.directory / "meta.json"
        return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None

    def save(self, step: int, model, optimizer, rng: random.Random) -> None:
        import mlx.core as mx
        from mlx.utils import tree_flatten

        self.directory.mkdir(parents=True, exist_ok=True)
        mx.save_safetensors(
            str(self.directory / "adapter.tmp.safetensors"), dict(tree_flatten(model.trainable_parameters()))
        )
        mx.save_safetensors(str(self.directory / "optimizer.tmp.safetensors"), dict(tree_flatten(optimizer.state)))
        (self.directory / "adapter.tmp.safetensors").replace(self.directory / "adapter.safetensors")
        (self.directory / "optimizer.tmp.safetensors").replace(self.directory / "optimizer.safetensors")
        version, state, gauss = rng.getstate()
        meta = {"step": step, "rng": [version, list(state), gauss], "saved": time.time()}
        (self.directory / "meta.json.tmp").write_text(json.dumps(meta), encoding="utf-8")
        (self.directory / "meta.json.tmp").replace(self.directory / "meta.json")

    def load(self, model, optimizer, rng: random.Random) -> int:
        import mlx.core as mx
        from mlx.utils import tree_unflatten

        meta = self.meta()
        model.load_weights(str(self.directory / "adapter.safetensors"), strict=False)
        optimizer.state = tree_unflatten(list(mx.load(str(self.directory / "optimizer.safetensors")).items()))
        mx.eval(model.trainable_parameters(), optimizer.state)
        version, state, gauss = meta["rng"]
        rng.setstate((version, tuple(state), gauss))
        return meta["step"]

    def clear(self) -> None:
        for name in ("meta.json", "adapter.safetensors", "optimizer.safetensors"):
            (self.directory / name).unlink(missing_ok=True)
        if self.directory.is_dir() and not any(self.directory.iterdir()):
            self.directory.rmdir()


def _batch(prompter: Prompter, text: str, images: tuple[Image.Image, ...], raw_questions: list[dict], golds: list[int]):
    import mlx.core as mx
    from mlx_vlm.utils import prepare_inputs

    tokenizer = prompter.tokenizer
    questions = [parse_question(q, "train") for q in raw_questions]
    context = Context(text, images)
    prefix = prepare_inputs(prompter.processor, images=list(images) or None, prompts=[prompter.prefix(context)])
    sequences, targets = [], []
    for question, gold in zip(questions, golds):
        suffix = tokenizer.encode(prompter.suffix(question), add_special_tokens=False)
        if question.kind == "integer":
            digits = [tokenizer.encode(d, add_special_tokens=False)[0] for d in str(gold)]
            sequences.append(suffix + digits)
            positions = list(range(len(suffix) - 1, len(suffix) + len(digits)))
            targets.append((positions, digits + [tokenizer.eos_token_id], None))
        else:
            sequences.append(suffix)
            targets.append(([len(suffix) - 1], [gold], len(prompter.options(question))))
    if prefix["input_ids"].shape[1] < SHORT_PREFIX and not images:
        head = prefix["input_ids"][0].tolist()
        sequences = [head + s for s in sequences]
        targets = [([p + len(head) for p in positions], answer, count) for positions, answer, count in targets]
        prefix = None
    width = max(map(len, sequences))
    pad = tokenizer.pad_token_id or 0
    ids = mx.array([s + [pad] * (width - len(s)) for s in sequences])
    return prefix, ids, targets


def _logits(model, prefix, ids):
    if prefix is None:
        out = model.language_model(ids)
    else:
        from ..inference.engine import repeat_cache

        cache = model.language_model.make_cache()
        extra = {k: v for k, v in prefix.items() if k not in ("input_ids", "pixel_values", "attention_mask")}
        model(prefix["input_ids"], prefix.get("pixel_values"), mask=prefix.get("attention_mask"), cache=cache, **extra)
        out = model.language_model(ids, cache=repeat_cache(cache, ids.shape[0]))
    return getattr(out, "logits", out)


def _loss(model, prefix, ids, targets, label_ids):
    import mlx.core as mx
    from mlx import nn

    logits = _logits(model, prefix, ids)
    losses = []
    for i, (positions, answer, count) in enumerate(targets):
        rows = logits[i, mx.array(positions)].astype(mx.float32)
        if count is not None:
            rows = rows[:, label_ids[:count]]
        losses.append(nn.losses.cross_entropy(rows, mx.array(answer)).mean())
    return sum(losses) / len(losses)
