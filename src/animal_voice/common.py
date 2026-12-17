import hashlib
import json
from pathlib import Path, PureWindowsPath


def canonical_bytes(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def object_hash(value):
    return hashlib.sha256(canonical_bytes(value)).hexdigest()


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_jsonl(path):
    records = []
    with Path(path).open(encoding="utf-8-sig") as stream:
        for line_no, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"第 {line_no} 行 JSON 无效：{exc.msg}") from exc
            if not isinstance(record, dict):
                raise ValueError(f"第 {line_no} 行必须是 JSON 对象")
            records.append(record)
    return records


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def safe_data_path(root, relative):
    if not isinstance(relative, str) or not relative.strip():
        raise ValueError("path 必须是非空相对路径")
    windows_path = PureWindowsPath(relative)
    normalized = relative.replace("\\", "/")
    parts = normalized.split("/")
    if windows_path.drive or windows_path.root or normalized.startswith("/") or ".." in parts or ":" in relative or "\x00" in relative:
        raise ValueError("path 不允许绝对路径、盘符、路径穿越或数据流")
    base = Path(root).resolve()
    target = base.joinpath(*parts).resolve()
    if not target.is_relative_to(base):
        raise ValueError("path 通过链接逃逸 data-root")
    return target
