"""Fetch pinned public metadata/source only; never download model weights or run GPU."""
import json
import struct
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "generation_v2_sources"
SOURCE_REV = "164420faa2b3f8a28bb013ccde7006422a616fc7"
TANGO_REV = "367005e963cb3a9fb2e03a46104d7de23e34ceea"
T5_REV = "0613663d0d48ea86ba8cb3d7a44f0f65dc596a2a"


def get(url, limit=2_000_000, offset=None):
    headers = {"User-Agent": "animal-voice-lab-research/2"}
    if offset is not None:
        headers["Range"] = f"bytes={offset}-{offset + limit - 1}"
    with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=90) as response:
        if offset and response.status != 206:
            raise RuntimeError("Server ignored range request; not downloading full weights")
        data = response.read(limit + (0 if offset is not None else 1))
    if len(data) > limit:
        raise ValueError("Public metadata exceeded safety size limit")
    return data


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    sources = {
        "tangoflux_model.py": f"https://raw.githubusercontent.com/declare-lab/TangoFlux/{SOURCE_REV}/tangoflux/model.py",
        "tangoflux_init.py": f"https://raw.githubusercontent.com/declare-lab/TangoFlux/{SOURCE_REV}/tangoflux/__init__.py",
        "tangoflux_requirements.txt": f"https://raw.githubusercontent.com/declare-lab/TangoFlux/{SOURCE_REV}/requirements.txt",
        "tangoflux_config.json": f"https://huggingface.co/declare-lab/TangoFlux/resolve/{TANGO_REV}/config.json",
        "flan_t5_config.json": f"https://huggingface.co/google/flan-t5-large/resolve/{T5_REV}/config.json",
        "medium_config.json": "https://huggingface.co/stabilityai/stable-audio-3-medium-base/resolve/c397d9a6912dc8b1f71a80e7b9673f4d307e7f8c/model_config.json",
    }
    for filename, url in sources.items():
        (OUT / filename).write_bytes(get(url))
        print(filename, flush=True)
    # Safetensors headers expose tensor names/shapes without deserializing code or weights.
    url = f"https://huggingface.co/declare-lab/TangoFlux/resolve/{TANGO_REV}/tangoflux.safetensors"
    size = struct.unpack("<Q", get(url + "?header=length", 8, 0))[0]
    if not 0 < size < 2_000_000:
        raise ValueError("Unexpected safetensors header length")
    raw = get(url + "?header=content", size, 8)
    header = json.loads(raw)
    (OUT / "tangoflux_safetensors_header.json").write_text(json.dumps(header, indent=2), encoding="utf-8")
    print(json.dumps({"header_bytes": size, "tensor_count": len(header), "text_encoder_keys": sum(k.startswith("text_encoder.") for k in header), "source_revision": SOURCE_REV}))


if __name__ == "__main__":
    main()
