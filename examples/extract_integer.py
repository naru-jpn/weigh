"""Read a bounded integer through the HTTP API."""

from monitor import decide

(answer,) = decide(
    [
        {
            "type": "integer",
            "instructions": "How many pending jobs are shown?",
            "minimum": 0,
            "maximum": 10000,
        }
    ]
)
print(answer["value"], answer["confidence"])
