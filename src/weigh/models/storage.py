"""Publish completed files without truncating existing model artifacts."""

import json
import os
import tempfile
from contextlib import contextmanager
from pathlib import Path


@contextmanager
def staged_file(path: Path):
    fd, name = tempfile.mkstemp(dir=path.parent, suffix=path.suffix)
    os.close(fd)
    tmp = Path(name)
    try:
        yield tmp
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def write_config(path: Path, config: dict):
    data = json.dumps(config, ensure_ascii=False, indent=2, allow_nan=False)
    with staged_file(path) as tmp:
        tmp.write_text(data + "\n", encoding="utf-8")
