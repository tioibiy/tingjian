"""Read-only, lazy catalogue for the removable Bird_audio_in_China collection."""
from __future__ import annotations

import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import stat
import threading
import unicodedata

ROOT = Path(os.environ.get("TINGJIAN_BIRD_ROOT") or
            Path(__file__).resolve().parents[2] / "data" / "Bird_audio_in_China").expanduser()
PAGE_SIZE = 10
AUDIO = {".wav", ".flac", ".ogg", ".mp3", ".aif", ".aiff"}
MEDIA = re.compile(r"/china/([a-f0-9]{32})/(clip\.wav|info)")


def _key(s):
    return re.sub(r"[\W_]+", " ", unicodedata.normalize("NFKC", s).casefold()).strip()


def _aliases(root):
    """Use Chinese/scientific names when the optional name list associates both."""
    name_list = root / "birds_list.json"
    try:
        if name_list.resolve(strict=True) != name_list or not name_list.is_file() or name_list.stat().st_size > 2**21:
            return {}
        data = json.loads(name_list.read_text(encoding="utf-8-sig"))
    except (ValueError, OSError, RuntimeError):
        return {}
    result = {}
    if isinstance(data, dict):
        records = data.items()
    elif isinstance(data, list):
        records = (("", x) for x in data)
    else:
        return {}
    for name, row in records:
        # The local list is keyed at genus level. Never infer species truth from a filename.
        if isinstance(row, dict) and name and row.get("sp") and row.get("en"):
            result[_key(name)] = _key(str(row["sp"]) + " " + str(row["en"]))
        fields = row.values() if isinstance(row, dict) else row if isinstance(row, list) else (row,)
        text = " ".join([name] + [x for x in fields if isinstance(x, str)])
        species = re.findall(r"\b[A-Z][a-z]+[ _.-][a-z]{2,}\b", text)
        chinese = re.findall(r"[\u3400-\u9fff]{2,}", text)
        if len(species) == 1 and len(chinese) == 1:
            a, b = _key(species[0]), _key(chinese[0])
            result[a] = b
            result[b] = a
    return result


def _searchable(relative, aliases):
    key = _key(relative)
    words = key.split()
    tokens = words + [a + " " + b for a, b in zip(words, words[1:])]
    return " ".join([key] + [aliases[k] for k in tokens if k in aliases])


def _pointer(file):
    return file.read(80).startswith((b"version https://git-lfs.github.com/spec/",
                                     b"version https://hawser.github.com/spec/"))


def _scan(root):
    # Skip links, Windows junctions, Git internals and unresolved LFS pointers.
    if root.resolve(strict=True) != root or not root.is_dir():
        raise OSError
    aliases = _aliases(root)
    pending = [root]
    pointers = unreadable = 0
    rows = []
    while pending:
        folder = pending.pop()
        try:
            if folder.resolve(strict=True) != folder:
                continue
            with os.scandir(folder) as entries:
                for entry in entries:
                    if entry.name.startswith(".") or entry.is_symlink():
                        continue
                    try:
                        info = entry.stat(follow_symlinks=False)
                        if getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT:
                            continue
                        path = Path(entry.path)
                        if stat.S_ISDIR(info.st_mode):
                            pending.append(path)
                            continue
                        if not stat.S_ISREG(info.st_mode) or path.suffix.casefold() not in AUDIO:
                            continue
                        if info.st_size <= 1024:
                            if path.resolve(strict=True) != path:
                                continue
                            with path.open("rb") as f:
                                if _pointer(f):
                                    pointers += 1
                                    continue
                            if info.st_size < 44:
                                unreadable += 1
                                continue
                        relative = path.relative_to(root).as_posix()
                        file_id = hashlib.sha256(relative.encode("utf-8")).hexdigest()[:32]
                        rows.append((file_id, relative, _searchable(relative, aliases)))
                    except (OSError, RuntimeError, UnicodeError):
                        unreadable += 1
        except (OSError, RuntimeError):
            if folder == root:
                raise
            unreadable += 1
    rows.sort(key=lambda row: row[1].casefold())
    message = f"收录 {len(rows):,} 段录音" if rows else "当前目录缺少可用录音"
    if pointers:
        message += f"，已跳过 {pointers:,} 个 Git LFS 指针"
    if unreadable:
        message += f"，另有 {unreadable:,} 项读取失败"
    return {i: (rel, key) for i, rel, key in rows}, message


class Catalogue:
    def __init__(self, root):
        self.root = Path(root).absolute()
        self.lock = threading.Lock()
        self.rows = {}
        self.status = None
        self.message = ""

    def _build(self):
        try:
            rows, message = _scan(self.root)
        except (OSError, RuntimeError):
            rows, message = {}, "请连接数据盘，确认 Bird_audio_in_China 目录可读后重试"
        with self.lock:
            self.rows = rows
            self.message = message
            self.status = "ready" if rows else "unavailable"

    def search(self, query):
        term = query.get("q", "").strip()
        page = str(query.get("page", "1"))
        if len(term) > 100 or not re.fullmatch(r"[1-9][0-9]{0,7}", page):
            raise ValueError("请检查搜索词和页码")
        with self.lock:
            if self.status is None or (self.status != "indexing" and query.get("refresh") == "1"):
                self.status = "indexing"
                self.message = "正在整理中国鸟鸣录音，首次读取可能需要一些时间"
                threading.Thread(target=self._build, name="china-catalogue", daemon=True).start()
            status, message, rows = self.status, self.message, self.rows
        if status != "ready":
            return dict(status=status, message=message, total=0, page=1, pages=0, items=[])
        words = _key(term).split()
        matches = [i for i, (_, key) in rows.items() if all(w in key for w in words)] if words else list(rows)
        total = len(matches)
        pages = (total + PAGE_SIZE - 1) // PAGE_SIZE
        page = min(int(page), max(pages, 1))
        items = []
        for file_id in matches[(page - 1) * PAGE_SIZE:page * PAGE_SIZE]:
            folder, _, name = rows[file_id][0].rpartition("/")
            items.append(dict(id=file_id, name=name, folder=folder or "Bird_audio_in_China"))
        return dict(status=status, message=message, total=total, page=page, pages=pages, items=items)

    def audio(self, file_id, start=None):
        import numpy as np
        import soundfile as sf

        if start is not None:
            try:
                start = float(start)
            except (TypeError, ValueError):
                raise ValueError("请填写片段起点，单位为秒") from None
            if not math.isfinite(start) or start < 0:
                raise ValueError("片段起点应为零或正数")
        with self.lock:
            if file_id not in self.rows:
                raise KeyError("请重新选择录音")
            path = self.root / self.rows[file_id][0]
        try:
            # A removable disk may have changed since indexing. Recheck before opening.
            resolved = path.resolve(strict=True)
            if resolved != path or not resolved.is_relative_to(self.root) or not resolved.is_file():
                raise ValueError("录音位置已变化，请刷新目录")
            with resolved.open("rb") as f:
                if _pointer(f):
                    raise ValueError("当前文件为 Git LFS 指针，请先下载录音")
                f.seek(0)
                with sf.SoundFile(f) as audio:
                    sr = audio.samplerate
                    if not 8000 <= sr <= 192000 or audio.channels not in (1, 2):
                        raise ValueError("请选择 8 至 192 kHz 的单声道或双声道录音")
                    if audio.frames < 0.05 * sr:
                        raise ValueError("录音长度低于 0.05 秒")
                    if start is None:
                        return dict(duration=audio.frames / sr, channels=audio.channels, sampleRate=sr)
                    if start >= audio.frames / sr:
                        raise ValueError(f"起点超出录音时长 {audio.frames / sr:.2f} 秒")
                    audio.seek(int(start * sr))
                    wave = audio.read(5 * sr, dtype="float32", always_2d=True)
        except (OSError, RuntimeError):
            raise ValueError("录音读取失败，请确认数据盘已连接并刷新目录") from None
        if len(wave) < 0.05 * sr or not np.isfinite(wave).all():
            raise ValueError("选段过短或含有无效采样，请调整起点")
        buf = io.BytesIO()
        sf.write(buf, wave, sr, format="WAV", subtype="PCM_16")
        return "audio/wav", buf.getvalue(), f"china-{file_id}.wav"


catalogue = Catalogue(ROOT)


def handle(method, path, query, body, upload):
    if method == "GET":
        if path == "/china":
            return catalogue.search(query)
        if match := MEDIA.fullmatch(path):
            return catalogue.audio(match[1], None if match[2] == "info" else query.get("start", "0"))
    return None


if __name__ == "__main__":
    import sys
    catalogue._build()
    print(json.dumps(catalogue.search({"q": " ".join(sys.argv[1:])}), ensure_ascii=False, indent=2))
