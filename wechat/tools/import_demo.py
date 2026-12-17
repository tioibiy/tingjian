"""核对小程序试听素材。默认读取网页公开选段，--apply 才将缺少的文件写入小程序。"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re

APP = Path(__file__).resolve().parents[1]
EXTRAS = {
    "miniprogram/demo/annotation.mp3": "2fcdc1e0272806a307e52ff215d53588a017eb5ef983804bdb19841d6675edc2",
    "miniprogram/demo/bird.wav": "d78acbafe679de80827aea93380c9010e71789d006c45422e5ffb0320d8a5d1c",
    "miniprogram/demo/cat.wav": "fe4adabfcab2fe13b6392ff58f0c6c0ad719d6a8f7ab21348d83385f147c087a",
    "miniprogram/demo/codec_pair_06_A.wav": "9c2dc9d09f3bbf948c8c7ac4cc8aad5731d92447b0fed8e7ea4ee3c7bfe8aedd",
    "miniprogram/demo/codec_pair_06_B.wav": "b02ea0cda4f285be92ddb74135102135e32bf56ea2f07b085ed281832cb8f680",
    "miniprogram/demo/generate-base.wav": "fbeb9f2d7fdaf50a3fb811d7a7be6a7f5349dc3e929e060bf5899c4a07298364",
    "miniprogram/demo/generate-trained.wav": "d9c6e417374c4afe7ff812f8e11a5b4a37047b4cde64bb10ba87fc64e78a9b94",
    "miniprogram/demo/husky.wav": "41d07abc9e310ac63d5abb8c548af41ca0493463061aa9f6bdb5a4228434f296",
    "miniprogram/demo/shiba.wav": "63ff975944800560d732a517caf03af7cd3f78bb080de98a7030fa982bfbc7f5",
    "tests/fixtures/annotation.wav": "14d044f68a860807bcfdbac5acc51b7065da7bad86e083fe5dadd32de2acb108",
}


def catalog(project):
    entries = json.loads((APP / "tools/pet_sources.json").read_text(encoding="utf-8"))
    pets = {}
    for item in entries:
        name = item["file"]
        if not re.fullmatch(r"pet-[a-z0-9-]+\.mp3", name) or name in pets:
            raise ValueError("请核对互动素材清单中的文件名")
        pets[name] = item["mp3_sha256"]
    if project is not None:
        source = project.expanduser().resolve(strict=True) / "wechat"
        files = {"miniprogram/demo/" + name: digest for name, digest in pets.items()}
        files.update(EXTRAS)
        return [(source / rel, rel, digest) for rel, digest in files.items()]
    public = APP.parent / "public"
    examples = json.loads((public / "examples.json").read_text(encoding="utf-8"))
    selected = {item["path"] for item in examples}
    return [(public / "media" / name, "miniprogram/demo/" + name, digest)
            for name, digest in pets.items() if "media/" + name in selected]


def checked_bytes(path, digest):
    if path.resolve(strict=True) != path or not path.is_file() or path.stat().st_size > 1_048_576:
        raise ValueError(f"请核对文件位置与大小 {path.name}")
    buf = path.read_bytes()
    if hashlib.sha256(buf).hexdigest() != digest:
        raise ValueError(f"校验失败，请核对版本 {path.name}")
    return buf


def import_samples(entries, apply=False):
    if not entries:
        raise ValueError("请核对 public/examples.json 与小程序的录音清单")
    pending = {}
    for src, rel, digest in entries:
        buf = checked_bytes(src, digest)
        dest = APP / rel
        if dest.resolve() != dest or not dest.is_relative_to(APP):
            raise ValueError(f"目标位置异常 {rel}")
        if dest.exists():
            checked_bytes(dest, digest)
        else:
            pending[dest] = buf
    if apply:
        for dest, buf in pending.items():
            dest.parent.mkdir(parents=True, exist_ok=True)
            with dest.open("xb") as f:
                f.write(buf)
    return len(pending)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, help="指定已有完整工程的根目录，导入其小程序示例和测试音频")
    parser.add_argument("--apply", action="store_true", help="校验全部输入后写入缺少的素材")
    args = parser.parse_args()
    try:
        entries = catalog(args.project)
        count = import_samples(entries, args.apply)
    except (KeyError, ValueError, OSError) as exc:
        parser.error(str(exc))
    action = "本次写入" if args.apply else "待写入"
    print(f"已核验 {len(entries)} 个文件，{action} {count} 个。")


if __name__ == "__main__":
    main()
