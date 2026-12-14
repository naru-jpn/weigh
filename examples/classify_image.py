"""Choose a region from a fixed list with the OpenAI Python SDK."""

from monitor import BASE_URL, KEY, MODEL, monitor_input
from openai import OpenAI

client = OpenAI(base_url=BASE_URL, api_key=KEY)
decision = client.decisions.create(
    model=MODEL,
    input=monitor_input(),
    questions=[
        {
            "type": "choice",
            "instructions": "Which region is shown?",
            "choices": [{"value": region} for region in ("us-east", "ap-northeast", "eu-west")],
        }
    ],
)
print(decision.answers[0].choice)
