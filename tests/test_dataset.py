"""Check JSONL parsing and image preprocessing."""

import json

import pytest
from PIL import Image

from weigh.models.spec import ImagePolicy
from weigh.training.dataset import load_jsonl, load_many, open_images


def test_load_jsonl_handles_defaults_and_single_or_multiple_images(tmp_path):
    img1 = tmp_path / "img1.png"
    img2 = tmp_path / "sub" / "img2.png"
    img2.parent.mkdir()
    Image.new("RGB", (8, 8), "red").save(img1)
    Image.new("RGB", (8, 8), "blue").save(img2)

    path = tmp_path / "sample.jsonl"
    rows = [
        {"questions": [{"type": "predicate", "instructions": "Q1?"}], "golds": [0]},
        {
            "id": "r2",
            "source": "ui",
            "context": "ctx",
            "image": "img1.png",
            "questions": [{"type": "integer", "instructions": "N?"}],
            "golds": [42],
        },
        {
            "images": ["img1.png", str(img2)],
            "questions": [{"type": "predicate", "instructions": "Q3?"}],
            "golds": [1],
        },
    ]
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    records = load_jsonl(path)
    assert len(records) == 3
    assert (
        records[0].id == "sample-1"
        and records[0].source == "sample"
        and records[0].context == ""
        and records[0].images == ()
    )
    assert records[1].id == "r2" and records[1].source == "ui" and records[1].images == (img1,)
    assert records[2].images == (img1, img2)

    opened = open_images(records[2].images)
    assert len(opened) == 2 and all(im.size == (8, 8) for im in opened)
    assert len(load_many([path, path])) == 6


def test_intuitive_inline_and_symbolic_golds(tmp_path):
    path = tmp_path / "inline.jsonl"
    row = {
        "context": "status",
        "questions": [
            {"type": "predicate", "name": "ok", "instructions": "OK?", "gold": True},
            {"type": "predicate", "name": "err", "instructions": "Error?", "gold": False},
            {
                "type": "choice",
                "name": "region",
                "instructions": "Region?",
                "choices": [{"value": "us-east"}, {"value": "ap-northeast"}],
                "gold": "ap-northeast",
            },
            {
                "type": "choice",
                "name": "flag",
                "instructions": "Bool vs str?",
                "choices": [{"value": True}, {"value": "true"}],
                "gold": "true",
            },
            {
                "type": "score",
                "name": "sev",
                "instructions": "Severity?",
                "levels": [{"label": "low"}, {"label": "med"}, {"label": "high"}],
                "gold": "high",
            },
            {"type": "integer", "name": "count", "instructions": "Count?", "gold": 142},
        ],
    }
    path.write_text(json.dumps(row) + "\n", encoding="utf-8")

    [record] = load_jsonl(path)
    assert record.golds == [0, 1, 1, 1, 2, 142]
    assert all("gold" not in q for q in record.questions)


def test_load_jsonl_validation_errors(tmp_path):
    def write_and_load(row):
        path = tmp_path / "bad.jsonl"
        path.write_text(json.dumps(row) + "\n", encoding="utf-8")
        return load_jsonl(path)

    with pytest.raises(ValueError, match="length mismatch"):
        write_and_load({"questions": [{"type": "predicate", "instructions": "Q?"}], "golds": []})

    with pytest.raises(ValueError, match="not both"):
        write_and_load({"questions": [{"type": "predicate", "instructions": "Q?", "gold": True}], "golds": [0]})

    with pytest.raises(ValueError, match="missing 'gold'"):
        write_and_load({"questions": [{"type": "predicate", "instructions": "Q?"}]})

    with pytest.raises(ValueError, match="predicate gold"):
        write_and_load({"questions": [{"type": "predicate", "instructions": "Q?", "gold": 2}]})

    with pytest.raises(ValueError, match="choice gold"):
        write_and_load(
            {"questions": [{"type": "choice", "instructions": "Q?", "choices": [{"value": "a"}], "gold": "b"}]}
        )

    with pytest.raises(ValueError, match="score gold"):
        write_and_load(
            {"questions": [{"type": "score", "instructions": "Q?", "levels": [{"label": "low"}], "gold": "high"}]}
        )

    with pytest.raises(ValueError, match="integer gold"):
        write_and_load({"questions": [{"type": "integer", "instructions": "Q?", "gold": True}]})


def test_load_many_limit_per_source_and_open_images_detail(tmp_path):
    small = tmp_path / "small.png"
    large = tmp_path / "large.png"
    Image.new("RGB", (100, 100), "red").save(small)
    Image.new("RGB", (2000, 1000), "blue").save(large)

    path = tmp_path / "multi.jsonl"
    rows = [
        {"source": "a", "questions": [{"type": "predicate", "instructions": "Q?", "gold": True}]},
        {"source": "a", "questions": [{"type": "predicate", "instructions": "Q?", "gold": False}]},
        {"source": "b", "questions": [{"type": "predicate", "instructions": "Q?", "gold": True}]},
    ]
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    limited = load_many([path], limit_per_source=1)
    assert [r.source for r in limited] == ["a", "b"]

    policy = ImagePolicy(
        max_images=8,
        max_pixels={"low": 40000, "auto": 100000, "high": 200000, "original": 4000000},
        high_upscale=1.5,
    )
    # Auto preserves small images and caps larger ones.
    s_auto, l_auto = open_images((small, large), policy=policy, detail="auto")
    assert s_auto.size == (100, 100)
    assert l_auto.size[0] * l_auto.size[1] <= 100000

    # High enlarges small images by 1.5.
    (s_high,) = open_images((small,), policy=policy, detail="high")
    assert s_high.size == (150, 150)

    # None preserves the original dimensions.
    (l_none,) = open_images((large,), policy=policy, detail="none")
    assert l_none.size == (2000, 1000)
