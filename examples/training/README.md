# Train a job status classifier

This small synthetic dataset demonstrates the commands. Eight reports are
too few to draw conclusions about accuracy or probability calibration.

Run from the repository root after `uv sync --extra dev`. Stop any running
model server first to free memory. Choose a fresh output directory.

```sh
uv run weigh train --data examples/training/train.jsonl --out models/my-classifier --epochs 1
uv run weigh calibrate --model-dir models/my-classifier --data examples/training/calibration.jsonl
uv run weigh evaluate --model-dir models/my-classifier --data examples/training/eval.jsonl
uv run weigh decide "Did the job fail?" --text "The build exited with an error." --model-dir models/my-classifier
```

Each JSONL line contains shared input and one or more labeled questions.

```json
{"context":"Job failed.","questions":[{"type":"predicate","instructions":"Did the job fail?","gold":true}]}
```

1. [Training](train.jsonl) fits a LoRA adapter to four reports.
2. [Calibration](calibration.jsonl) uses two separate reports to fit a mapping
   from the model's raw scores to probabilities. It updates the local model configuration.
3. [Evaluation](eval.jsonl) checks the resulting model on two unseen reports.

When replacing the examples, keep related reports from the same incident in
one split to avoid leaking information into evaluation. See the
[training guide](../../docs/training.md) for the full dataset format.
