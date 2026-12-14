# HTTP API

Start `uv run weigh serve --model weigh-2b-base`. The default origin is `http://127.0.0.1:8000`. The server implements a subset of the OpenAI Decisions API and extends it with [bounded integer extraction](#bounded-integer-extraction).

| Method and path | Result |
| --- | --- |
| `GET /health` | Status and loaded model name |
| `GET /v1/models` | Model IDs, including aliases, in `data` |
| `POST /v1/decisions` | One answer per question in request order |
| `GET /docs` | Interactive API explorer |

## Send a request

```sh
curl -fsS http://127.0.0.1:8000/v1/decisions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "weigh-2b-base",
    "input": "Warning. There are 142 pending jobs.",
    "questions": [
      {"name":"alert","type":"predicate","instructions":"Is there a warning?"},
      {"name":"count","type":"integer","instructions":"How many jobs are pending?","minimum":0,"maximum":10000}
    ]
  }'
```

Use a served `model` ID, shared `input` and an array of 1–400 `questions`. The server accepts `safety_identifier`, `prompt_cache_key` and `prompt_cache_options` for compatibility and ignores their values. Other unknown top-level fields produce HTTP 400.

## Shared input

Pass a string or an array of messages. Each message has a `role` and `content` (a string or an array of parts). The default item type is `message`. Roles are `user`, `assistant`, `system` and `developer`. The last two allow only text and refusal parts.

| Part type | Required field |
| --- | --- |
| `input_text` or `output_text` | `text` string |
| `refusal` | `refusal` string |
| `input_json` | `data` object or array |
| `input_image` | `image_url` string, with optional `detail` |

The server also renders `function_call`, `function_call_output`, `custom_tool_call` and `custom_tool_call_output` input items as text. It does not execute tools.

For local images use a Base64 data URL, as in [monitor.py](../examples/monitor.py). HTTP(S) URLs must resolve to public addresses and return 200 directly. Redirects are disabled. The server fetches external images even when a previous request used the same URL.

| Image detail | Default pixel cap | Behavior |
| --- | ---: | --- |
| `low` | 409,600 | Reduce image processing work |
| `auto` | 1,048,576 | Default |
| `high` | 2,097,152 | Scale by 1.5 before applying the cap |
| `original` | 4,194,304 | Preserve dimensions up to the cap |

The [model configuration](models.md#configuration) controls these defaults.

## Questions and answers

Every question needs `type` and `instructions`. Instructions accept a string or a nonempty array of `input_text` and `input_json` parts. Put images in shared input. Each answer echoes its `type` and optional string `name` (null if omitted).

| Type | Additional question fields | Answer fields |
| --- | --- | --- |
| `predicate` | None | `probability` of yes |
| `choice` | `choices` with 2–255 unique string or boolean `value` entries | Winning `choice`, `confidence` and `probabilities` |
| `score` | `levels` with 2–10 ordered string `label` entries | `score`, `confidence` and `probabilities` |
| `integer` | Optional `minimum` and `maximum` | `value` and `confidence` |

Each choice or level is an object and may include a string `description`. The probability list follows input order. Each item has `value` and `probability`. For scores, `value` is the zero-based level index and the item also includes `label`. Confidence for choice and score is the largest probability. The score is the probability-weighted mean index. For probabilities 0.1, 0.3 and 0.6, the score is 1.5 and confidence is 0.6.

### Bounded integer extraction

Extract a whole number without listing possible values. Both bounds are optional, inclusive integers. Values and bounds have at most 18 digits excluding the sign. The minimum cannot exceed the maximum.

A possible answer from the request above is shown below.

```json
{"type":"integer","name":"count","value":142,"confidence":0.98}
```

The decoder accepts only steps that can still reach an allowed integer. If the input says 142 and the maximum is 100, a valid answer can still be wrong. Confidence multiplies conditional probabilities along the chosen path, including termination and excluding separators. It is an uncalibrated sequence score. Evaluate it on labeled data before relying on a threshold.

## Python compatibility

Use the typed OpenAI Python SDK for `predicate`, `choice` and `score`. Set the base URL to `http://127.0.0.1:8000/v1`. See the [text](../examples/quickstart.py) and [image](../examples/classify_image.py) examples. For any batch containing `integer`, use [HTTP JSON](../examples/batch_questions.py) because the SDK's typed answer union omits that type. The CLI supports all four.

## Response and caching

The response contains `model`, `answers` and `usage`. Input tokens count the shared prefix once plus every question. The four most recently used prefixes are retained in memory per engine. Reuse appears in `usage.input_tokens_details.cached_tokens`. Output tokens count integer generation. `total_tokens` sums input and output. Cache writes and reasoning tokens are reported as zero.

## Access and limits

The default listener is loopback. Set `WEIGH_API_KEY` to require `Authorization: Bearer <key>` on every route, including health and documentation. Use printable ASCII without surrounding spaces. For non-loopback access, both a key and `--allow-remote` are required. The server speaks plain HTTP. Use TLS termination or an encrypted tunnel for remote connections.

- The request body limit is 32 MiB including JSON and Base64 overhead.
- Each image is limited to 20 MiB and 40 megapixels before resizing. Both presets allow eight images.
- Up to four decision requests can be active per process. GPU work is serialized.

## Errors

Read `error.message`, `error.type`, `error.param` and `error.code`. The last two can be null.

| HTTP | Code or condition | Action |
| --- | --- | --- |
| 400 | Invalid JSON, input or question | Inspect `param` and correct the request |
| 401 | `invalid_api_key` | Check the bearer key |
| 404 | `model_not_found` | Query `/v1/models` |
| 413 | `request_too_large` | Reduce the body size |
| 429 | `server_busy` | Reduce concurrency and retry with backoff |
| 500 | `inference_error` | Inspect the local server log |

[Documentation index](README.md) · [Troubleshooting](troubleshooting.md)
