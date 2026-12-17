import re
from urllib.parse import urlparse

from .common import file_hash, safe_data_path

REQUIRED_TEXT = ("recording_id", "recording_group", "label", "source_dataset", "source_url", "license", "license_url", "split", "path", "sha256")


def validate_manifest(records, data_root, check_files=True):
    errors = []
    warnings = []
    ids, groups, hashes = set(), {}, {}
    if not records:
        errors.append("manifest 为空")
    for index, row in enumerate(records, 1):
        prefix = f"第 {index} 条"
        if not isinstance(row, dict):
            errors.append(f"{prefix}: 必须是对象")
            continue
        missing = [name for name in REQUIRED_TEXT if not isinstance(row.get(name), str) or not row[name].strip()]
        if missing:
            errors.append(f"{prefix}: 缺少非空字段 {', '.join(missing)}")
            continue
        identity = row["recording_id"]
        if identity in ids:
            errors.append(f"{prefix}: recording_id 重复: {identity}")
        ids.add(identity)
        if row["split"] not in {"train", "validation", "test"}:
            errors.append(f"{prefix}: split 必须是 train/validation/test")
        for field in ("source_url", "license_url"):
            parsed = urlparse(row[field])
            if parsed.scheme not in {"https", "http"} or not parsed.netloc:
                errors.append(f"{prefix}: {field} 必须是有效 http(s) 地址")
        if row["license"].strip().lower() in {"unknown", "todo", "tbd", "未定", "未知"}:
            errors.append(f"{prefix}: license 尚未核实")
        if not re.fullmatch(r"[0-9a-fA-F]{64}", row["sha256"]):
            errors.append(f"{prefix}: sha256 必须是 64 位十六进制")
        group = row["recording_group"]
        previous = groups.setdefault(group, row["split"])
        if previous != row["split"]:
            errors.append(f"{prefix}: 录音组 {group} 跨 split 泄漏 ({previous}/{row['split']})")
        digest = row["sha256"].lower()
        previous = hashes.setdefault(digest, row["split"])
        if previous != row["split"]:
            errors.append(f"{prefix}: 相同 sha256 跨 split 泄漏 ({previous}/{row['split']})")
        try:
            target = safe_data_path(data_root, row["path"])
            if check_files:
                if not target.is_file():
                    errors.append(f"{prefix}: 音频文件不存在: {row['path']}")
                elif file_hash(target) != digest:
                    errors.append(f"{prefix}: 文件 sha256 与 manifest 不符")
        except (ValueError, OSError) as exc:
            errors.append(f"{prefix}: {exc}")
    if not check_files:
        warnings.append("仅检查元数据，未验证文件存在及实际哈希")
    warnings.append("字段完整不等于许可证已授权；仍需逐来源核实训练、再分发及署名条件。哈希不能发现转码/裁剪后的近重复音频。")
    return {"valid": not errors, "records": len(records), "file_hashes_checked": check_files, "errors": errors, "warnings": warnings}
