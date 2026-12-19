# weigh

Local decisions for images and text on Apple Silicon. Ask up to 400 questions
about one input and get probabilities, choices, scores or integers.

## Quick start

Use Python 3.12 on an Apple Silicon Mac.

```sh
uv tool install --python 3.12 weigh
weigh doctor
weigh decide "Did the job fail?" --text "The job stopped with an error."
```

The first decision downloads the selected model from Hugging Face. The package
includes two presets and no weights. Inference runs locally.

[Examples](https://github.com/naru-jpn/weigh/tree/main/examples) ·
[HTTP API](https://github.com/naru-jpn/weigh/blob/main/docs/api.md) ·
[Models and licenses](https://github.com/naru-jpn/weigh/blob/main/docs/models.md)
