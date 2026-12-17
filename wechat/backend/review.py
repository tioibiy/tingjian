"""Read-only access to public listening panels. No answer keys or test-set audio."""
import base64
import hashlib
import io
import json
import re
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FSD = ROOT / "data" / "generation_quality_v3"
BIRD = ROOT / "bird-call-lab"
RARE = BIRD / "reports" / "rare_review_v1"
KINDS = ("priority", "full", "rare", "codec", "paired", "lora", "soundscape")


def _read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _lines(path):
    return [json.loads(s) for s in path.read_text(encoding="utf-8-sig").splitlines() if s.strip()]


def _file(directory, name):
    """Only direct children of the expected media folder, including after migration."""
    base = directory.resolve()
    src = (base / name).resolve()
    if src.parent != base or src.suffix.lower() not in {".wav", ".flac"}:
        raise ValueError("音频文件超出当前清单范围")
    return src


def _animals(kind, media):
    keys = ("audio_id", "sha256", "source_id", "source_url", "author", "license", "label",
            "split", "duration_seconds", "call_labels", "technical_flags", "candidate_caption",
            "group_rank", "first_batch", "start_seconds", "end_seconds")
    if kind == "priority":
        rows = _lines(FSD / "priority_queue.jsonl")
    else:
        rows = _lines(FSD / "train_review_queue.jsonl") + _lines(FSD / "validation_review_queue.jsonl")
    result = []
    for item in rows:
        if item["split"] not in ("train", "validation"):
            continue
        row = {k: item[k] for k in keys if k in item}
        source_id = row["source_id"]
        if not re.fullmatch(r"[0-9]+", source_id):
            raise ValueError("素材编号格式错误")
        row["src"] = media(_file(FSD / "audio", source_id + ".wav"), row["sha256"])
        result.append(row)
    return {"items": result}


def _rare(media):
    audit = _read(RARE / "audit.json")
    result = {k: audit[k] for k in ("queue_sha256", "inputs")}
    for label, manifest, digest, base in (
        ("items", "candidates.jsonl", "queue_sha256", RARE / "audio"),
        ("refs", "references.jsonl", "references_sha256", BIRD / "data" / "ceb_rare_training_v1"),
    ):
        path = RARE / manifest
        if hashlib.sha256(path.read_bytes()).hexdigest() != audit[digest]:
            raise ValueError("鸟鸣清单校验失败，请检查筛选记录")
        rows = _lines(path)
        for item in rows:
            item["src"] = media(_file(base, Path(item["preview"]).name),
                                item.get("preview_sha256", item["sha256"]))
        result[label] = rows
    return result


def _blind(kind, media):
    reports = ROOT / "reports"
    if kind == "codec":
        base = reports / "codec_quality_v3"
        items = []
        for i, item in enumerate(_read(base / "protocol.json")["selected"], 1):
            group = f"pair_{i:02}"
            clips = [{"slot": slot, "trial_id": f"{group}_{slot}",
                      "src": media(_file(base / "listening", f"{group}_{slot}.wav"))}
                     for slot in "AB"]
            row = {k: item[k] for k in ("label", "duration_seconds", "source_id", "source_url",
                                         "author", "license")}
            items.append(dict(row, pair_id=group, clips=clips))
        return {"items": items}
    if kind == "paired":
        base = reports / "paired_listening_v1" / "participant"
        panel = _read(base / "listening.json")
        panel["items"] = panel.pop("pairs")
        for row in panel["items"]:
            for clip in row["clips"]:
                clip["src"] = media(_file(base / "audio", Path(clip["audio_file"]).name))
        return panel
    base = reports / "lora_strength_v3" / "participant"
    panel = _read(base / "manifest.json")
    panel["items"] = panel.pop("groups")
    for row in panel["items"]:
        for mode in ("strength", "clipping"):
            for clip in row[mode]:
                clip["src"] = media(_file(base / "audio", Path(clip.pop("audio")).name))
    return panel


def _soundscape(media):
    # The frozen report embeds its two gain-adjusted FLAC examples directly.
    page = (BIRD / "reports" / "soundscape_v1" / "index.html").read_text(encoding="utf8")
    items = []
    for clip in page.split('<div class="clip">')[1:]:
        audio = re.search(r'data:audio/flac;base64,([^"]+)', clip)
        title = re.search(r"<b>(.*?)</b>", clip)
        info = re.search(r"<p>(.*?)</p>", clip, re.S)
        credit = re.search(r"<small>(.*?)</small>", clip)
        if not all((audio, title, info, credit)):
            raise ValueError("请检查声景报告中的试听样例")
        lines = re.sub(r"<br\s*/?>\s*", "\n", info[1])
        items.append({"title": title[1], "info": re.sub(r"<[^>]+>", "", lines), "credit": credit[1],
                      "src": media(base64.b64decode(audio[1], validate=True))})
    metrics = _read(BIRD / "reports" / "soundscape_v1" / "candidate.json")["confirmation"]
    return {"items": items, "metrics": metrics}


@lru_cache(maxsize=len(KINDS))
def panel(kind):
    if kind not in KINDS:
        raise ValueError("未知的核听任务")
    files = []

    def media(source, expected=None):
        files.append((source, expected))
        return f"/review/{kind}/{len(files) - 1}.wav"

    if kind in ("priority", "full"):
        data = _animals(kind, media)
    elif kind == "rare":
        data = _rare(media)
    elif kind == "soundscape":
        data = _soundscape(media)
    else:
        data = _blind(kind, media)
    if not data["items"]:
        raise ValueError("当前核听清单为空")
    # Separate drafts for each input revision. A change to the public list invalidates old indices.
    data["revision"] = hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()[:24]
    return data, files


def _audio(source, expected):
    import soundfile as sf

    data = source if isinstance(source, bytes) else source.read_bytes()
    if expected and hashlib.sha256(data).hexdigest() != expected:
        raise ValueError("核听音频校验失败，请检查原始文件")
    # Preserve the panel's matched levels and channels on mobile clients. No normalisation.
    f = io.BytesIO(data)
    with sf.SoundFile(f) as sound:
        if sound.format == "WAV" and sound.subtype == "PCM_16":
            return data
        pcm = sound.read(dtype="float32")
        output = io.BytesIO()
        sf.write(output, pcm, sound.samplerate, format="WAV", subtype="PCM_16")
        return output.getvalue()


def handle(method, path, query, body, upload):
    if method != "GET" or not path.startswith("/review/"):
        return None
    match = re.fullmatch(r"/review/([a-z]+)(?:/([0-9]{1,5})\.wav)?", path)
    if not match or match[1] not in KINDS:
        return None
    public, files = panel(match[1])
    if match[2] is None:
        return public
    number = int(match[2])
    if number >= len(files):
        return None
    return "audio/wav", _audio(*files[number]), f"{match[1]}_{number}.wav"
