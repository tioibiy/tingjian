"""Offline counter for feedback downloaded from the Tingjian browser app."""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime
import json
from pathlib import Path
import re
import stat
import sys
import unicodedata
from uuid import UUID


VERSION = "2026.12.17"
FIELDS = {"schema", "id", "version", "createdAt", "role", "task", "outcome", "comment", "consent"}
ROLES = {"pet": "养宠人", "bird": "观鸟者", "study": "学习与研究", "other": "其他"}
TASKS = {"pet": "猫犬分析", "bird": "鸟鸣检索", "label": "声段标注", "export": "导出", "access": "打开与访问"}
OUTCOMES = {"done": "顺利完成", "difficult": "遇到困难后完成", "blocked": "未完成"}
MAX_BYTES = 16384
UTC = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}(?:\.[0-9]{1,6})?(?:Z|\+00:00)")


def unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON key")
        result[key] = value
    return result


def validate(data: bytes) -> dict:
    if len(data) > MAX_BYTES:
        raise ValueError("file too large")
    row = json.loads(data.decode("utf-8-sig"), object_pairs_hook=unique_object)
    if not isinstance(row, dict) or set(row) != FIELDS:
        raise ValueError("field mismatch")
    if row["consent"] is not True or any(type(row[k]) is not str for k in FIELDS - {"consent"}):
        raise ValueError("invalid field type or consent")
    if row["schema"] != "tingjian-feedback-v1" or row["version"] != VERSION:
        raise ValueError("different schema or release")
    uid = UUID(row["id"])
    if uid.version != 4 or str(uid) != row["id"].lower():
        raise ValueError("invalid UUID")
    row["id"] = str(uid)
    stamp = row["createdAt"]
    if not UTC.fullmatch(stamp):
        raise ValueError("UTC timestamp required")
    datetime.fromisoformat(stamp.replace("Z", "+00:00"))
    if row["role"] not in ROLES or row["task"] not in TASKS or row["outcome"] not in OUTCOMES:
        raise ValueError("unknown category")
    comment = row["comment"]
    forbidden = {"Cc", "Cs", "Cf"}
    if not 1 <= len(comment) <= 500 or not comment.strip() or any(
        unicodedata.category(ch) in forbidden and ch not in "\r\n\t\u200d" for ch in comment
    ) or not comment.replace("\u200d", "").strip():
        raise ValueError("invalid comment")
    return row


def collect(directory: Path):
    """Skip links and count each UUID once. Quarantine IDs with conflicting content."""
    rows = {}
    rejected = []
    conflicts = set()
    duplicates = 0
    files = sorted((p for p in directory.iterdir() if p.suffix.lower() == ".json"), key=lambda p: p.name)
    for number, path in enumerate(files, 1):
        try:
            info = path.lstat()
            if not stat.S_ISREG(info.st_mode) or getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT:
                raise ValueError("link or special file")
            with path.open("rb") as stream:
                row = validate(stream.read(MAX_BYTES + 1))
        except (ValueError, OSError, RecursionError):
            rejected.append(number)
            continue
        uid = row["id"]
        if uid in conflicts:
            continue
        if uid not in rows:
            rows[uid] = row
        elif rows[uid] == row:
            duplicates += 1
        else:
            conflicts.add(uid)
            del rows[uid]
    return rows, rejected, conflicts, duplicates


def render(batch, comments: bool = False) -> str:
    rows, rejected, conflicts, duplicates = batch
    counts = Counter((row["task"], row["outcome"]) for row in rows.values())
    lines = [
        "# 听见试用反馈" + (" · 组内核对稿" if comments else ""),
        "",
        f"版本 {VERSION}。共计 {len(rows)} 份有效反馈，按反馈编号计数，同一人可提交多份。",
        f"合并重复文件 {duplicates} 份。校验排除 {len(rejected)} 份文件，另有 {len(conflicts)} 个冲突编号整组隔离。",
        "",
        "| 任务 | " + " | ".join(OUTCOMES.values()) + " | 合计 |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    totals = Counter()
    for key, title in TASKS.items():
        values = [counts[key, outcome] for outcome in OUTCOMES]
        totals.update({outcome: counts[key, outcome] for outcome in OUTCOMES})
        lines.append("| " + title + " | " + " | ".join(map(str, values + [sum(values)])) + " |")
    lines.append("| 合计 | " + " | ".join(str(totals[key]) for key in OUTCOMES) + f" | {len(rows)} |")
    if not rows:
        lines.extend(["", "本批次有效反馈为零。"])
        return "\n".join(lines) + "\n"
    lines.extend(["", "## 反馈索引", "", "请在改动记录和复测记录中沿用对应编号。"])
    if comments:
        lines.extend(["", "此稿含原始意见，限小组内部核对。公开展示请另行征求授权。"])
    for uid, row in sorted(rows.items()):
        task, result = TASKS[row["task"]], OUTCOMES[row["outcome"]]
        lines.extend(["", f"`{uid}`　{task} · {result}"])
        if comments:
            # One indented code line, even for embedded newlines or Markdown fences.
            literal = " ".join(row["comment"].split())
            lines.extend(["", "    " + literal])
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="按任务汇总本地试用反馈。只读取指定目录第一层的 JSON。")
    parser.add_argument("directory", type=Path, help="存放本次反馈的文件夹")
    parser.add_argument("-o", "--output", type=Path, required=True, help="新建 Markdown 文件，使用 .md 后缀")
    parser.add_argument("--comments", action="store_true", help="附带组内查阅的原始意见")
    args = parser.parse_args(argv)
    if args.output.suffix.lower() != ".md":
        parser.error("请指定 .md 文件")
    try:
        batch = collect(args.directory)
        report = render(batch, args.comments)
        with args.output.open("x", encoding="utf-8", newline="\n") as handle:
            handle.write(report)
    except FileExistsError:
        parser.error("目标文件已存在，请为本次汇总指定新文件名")
    except OSError:
        parser.error("请检查输入目录和输出文件夹的读写权限")
    rows, rejected, conflicts, duplicates = batch
    print(f"有效反馈 {len(rows)} 份，合并重复文件 {duplicates} 份。")
    if rejected:
        print("校验排除的文件序号，按文件名升序从 1 开始计数", *rejected, file=sys.stderr)
    if conflicts:
        print("请人工核对以下冲突编号", *sorted(conflicts), file=sys.stderr)
    return 1 if rejected or conflicts or not rows else 0


if __name__ == "__main__":
    sys.exit(main())
