"""Shared configuration and PNG input for the image examples."""

import base64
import os
from pathlib import Path

import httpx

BASE_URL = os.getenv("WEIGH_BASE_URL", "http://127.0.0.1:8000/v1").rstrip("/")
MODEL = os.getenv("WEIGH_MODEL", "weigh-2b-base")
KEY = os.getenv("WEIGH_API_KEY") or "unused"


def monitor_input():
    png = Path(__file__).parent / "assets/monitor.png"
    url = "data:image/png;base64," + base64.b64encode(png.read_bytes()).decode()
    return [{"role": "user", "content": [{"type": "input_image", "image_url": url}]}]


def decide(questions):
    response = httpx.post(
        f"{BASE_URL}/decisions",
        headers={"Authorization": f"Bearer {KEY}"},
        json={"model": MODEL, "input": monitor_input(), "questions": questions},
        timeout=120,
    )
    response.raise_for_status()
    return response.json()["answers"]
