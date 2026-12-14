# Training and calibration

Start by evaluating the base model on examples from your task. If it often picks the wrong answer, try fine-tuning. If it ranks answers well but its probabilities are unreliable, try calibration on a writable [model configuration](models.md#create-a-writable-configuration).

## Prepare three datasets

| Split | Purpose |
| --- | --- |
| [Training](../examples/training/train.jsonl) | Learn a LoRA adapter from labeled questions |
| [Calibration](../examples/training/calibration.jsonl) | Fit probability mappings after training |
| [Evaluation](../examples/training/eval.jsonl) | Measure performance on unseen cases |

Group related records before splitting. For example, keep screenshots from the same incident together. Reserve evaluation data until you finish choosing settings and thresholds. The eight synthetic reports in the [example](../examples/training/README.md) demonstrate the commands. They are too few for meaningful estimates.

## Label records

Write one JSON object per line. Each record shares its context and images across all questions.

```jsonl
{"context":"Job failed.","questions":[{"type":"predicate","instructions":"Did the job fail?","gold":true}]}
{"image":"../assets/monitor.png","questions":[{"type":"integer","instructions":"How many pending jobs are shown?","minimum":0,"maximum":10000,"gold":142}]}
```

Image paths are relative to the JSONL file. The second example assumes a file inside `examples/training/`. Use `images` for a list of paths. Optional `id` and `source` fields identify records and group metrics. The default source is the filename stem.

Use the [API question schema](api.md#questions-and-answers) with a `gold` field on every question. Alternatively, put an aligned `golds` array on the record. Choose one convention per record.

| Type | Accepted gold |
| --- | --- |
| `predicate` | Prefer JSON `true` or `false`. Numeric indices mean **0 for yes, 1 for no**. |
| `choice` | Exact choice value, including its type, or zero-based index |
| `score` | Level label or zero-based index |
| `integer` | Exact integer within the question's bounds |

## Train an adapter

Stop any local model server to free memory. Choose a fresh output directory to avoid replacing an existing adapter.

```sh
uv run weigh train --model weigh-2b-base --data examples/training/train.jsonl \
  --out models/my-classifier --epochs 1
```

LoRA learns a small set of weight updates while retaining the base weights. The output directory holds `weigh.json` and `adapter.safetensors`. The warning about skipped calibration is expected when running each step separately.

To calibrate automatically, add `--calib-data examples/training/calibration.jsonl` to the training command. For interrupted runs, repeat the original command with `--resume` while its checkpoint exists. Keep the same data and settings. See [training flags](cli.md#train).

## Calibrate probabilities

If many reports receive a 0.8 probability of failure, about 80% of those reports should describe actual failures. Calibration fits a mapping from raw model scores to probabilities using separate labeled data.

```sh
uv run weigh calibrate --model-dir models/my-classifier --data examples/training/calibration.jsonl
```

This updates `weigh.json` in place. Predicates use a logistic function of the yes/no logit difference. Choices and scores each get a temperature for their softmax. Types absent from the calibration data retain their settings. Integer extraction supports training and evaluation, but calibration leaves its sequence confidence unchanged.

## Read the metrics

```sh
uv run weigh evaluate --model-dir models/my-classifier --data examples/training/eval.jsonl
```

Look at the sample count `n` for each source and type before interpreting the results.

| Metric | Interpretation |
| --- | --- |
| Accuracy | Fraction of correct answers. Scores use the most probable level. Integers require an exact match. |
| Chance | Average uniform guessing baseline for finite options |
| Predicate AUROC | How well the yes probability ranks true cases above false cases |
| Integer AUROC | How well sequence confidence ranks correct readings above incorrect ones |
| ECE | Weighted mean gap across ten bins between predictions and observed frequency. Lower is better. |
| Time per record | Includes image loading and all questions in that record after model warm-up |

Predicate ECE compares yes probabilities with the frequency of true labels. Integer ECE compares confidence with exact-match frequency. AUROC needs both classes, so an all-correct integer sample has undefined AUROC. Choice and score do not report AUROC or ECE.

## Use the result

```sh
uv run weigh decide "Did the job fail?" --text "The build exited with an error." --model-dir models/my-classifier
uv run weigh serve --model-dir models/my-classifier
```

Use `my-classifier` as the client model ID with this server. Restart it after changing the adapter or calibration.

[Documentation index](README.md) · [Models](models.md) · [Architecture](architecture.md)
