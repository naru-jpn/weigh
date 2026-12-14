"""Ask five questions about one image in a single HTTP request."""

from monitor import decide

questions = [
    {"type": "predicate", "name": "has_warning", "instructions": "Is a warning displayed?"},
    {"type": "predicate", "name": "maintenance", "instructions": "Does it say maintenance mode?"},
    {
        "type": "choice",
        "name": "region",
        "instructions": "Which region is shown?",
        "choices": [{"value": "us-east"}, {"value": "ap-northeast"}, {"value": "eu-west"}],
    },
    {
        "type": "score",
        "name": "severity",
        "instructions": "Rate the severity of the warning.",
        "levels": [{"label": "low"}, {"label": "medium"}, {"label": "high"}],
    },
    {
        "type": "integer",
        "name": "pending",
        "instructions": "How many pending jobs are shown?",
        "minimum": 0,
        "maximum": 10000,
    },
]

for answer in decide(questions):
    print(answer)
