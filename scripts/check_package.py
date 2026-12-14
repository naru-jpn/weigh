"""Check a freshly built wheel and source archive without loading model weights."""

import hashlib
import json
import sys
import tarfile
import zipfile
from email.parser import BytesHeaderParser
from pathlib import Path

# SHA-256 of the MIT license including the project copyright notice.
LICENSE_SHA256 = "3466a010816de031c61004e67838085cba91cdaabbe20878fd6e69bf84052eb4"


def check(path: Path) -> None:
    expected = {"weigh-2b-base", "weigh-4b-base"}
    configs = []
    licenses = []
    expressions = []

    def inspect(name, read):
        member = Path(name)
        if name.endswith((".dist-info/METADATA", "/PKG-INFO")):
            headers = BytesHeaderParser().parsebytes(read())
            expressions.append(headers.get("License-Expression"))
        if member.name == "LICENSE":
            licenses.append(hashlib.sha256(read()).hexdigest())
        if (
            name.endswith((".safetensors", ".npz", ".gguf", ".env", ".pem", ".key", ".pyc"))
            or member.name.startswith(".env.")
            or set(member.parts).intersection({"checkpoint", "__pycache__", ".venv", ".git"})
        ):
            raise ValueError(f"Unexpected artifact: {name}")
        if name.endswith("/weigh.json"):
            config = json.loads(read())
            model = config["name"]
            if not name.endswith(f"weigh/models/presets/{model}/weigh.json") or config["adapter"] is not None:
                raise ValueError(f"Unexpected model configuration: {name}")
            if config["calibration"] != {
                "predicate": {"a": 1, "b": 0},
                "choice": {"temperature": 1},
                "score": {"temperature": 1},
            }:
                raise ValueError(f"Unexpected calibration: {name}")
            configs.append(model)

    if path.suffix == ".whl":
        with zipfile.ZipFile(path) as wheel:
            for name in wheel.namelist():
                inspect(name, lambda n=name: wheel.read(n))
    else:
        with tarfile.open(path) as archive:
            for entry in archive:
                if entry.isfile():
                    inspect(entry.name, lambda member=entry: archive.extractfile(member).read())
    if expressions != ["MIT"]:
        raise ValueError(f"Missing or unexpected license metadata in {path.name}")
    if licenses != [LICENSE_SHA256]:
        raise ValueError(f"Missing or unexpected license text in {path.name}")
    if sorted(configs) != sorted(expected):
        raise ValueError(f"Unexpected presets: {configs}")
    print(f"{path.name} OK")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit("Pass the wheel and source archive paths")
    for argument in sys.argv[1:]:
        check(Path(argument))
