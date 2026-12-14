"""Check a job report using the OpenAI Python SDK."""

import os

from openai import OpenAI

client = OpenAI(
    base_url=os.getenv("WEIGH_BASE_URL", "http://127.0.0.1:8000/v1"),
    api_key=os.getenv("WEIGH_API_KEY") or "unused",
)
decision = client.decisions.create(
    model=os.getenv("WEIGH_MODEL", "weigh-2b-base"),
    input="The job stopped with an error.",
    questions=[{"type": "predicate", "instructions": "Did the job fail?"}],
)
print(decision.answers[0].probability)
