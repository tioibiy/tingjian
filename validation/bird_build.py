"""Build a browser search index from the original CEB source split.

Run with Python, NumPy, soundfile and Node.js. Only temporary PCM is decoded.
"""
import argparse
import base64
import hashlib
import json
from pathlib import Path
import struct
import subprocess
import tempfile

import numpy as np
import soundfile as sf

HERE = Path(__file__).resolve().parents[1] / "public/birds"
SAMPLE = "XC764837"
MANIFEST = "afac6c5b8828d6d849bdb554c80033f7d8327b87dc55c12070136f50a9a50975"
SPLIT = "a85e9a7726e39de181305dd3b3bdf823b8b8999da139744648f2a22b56c2f697"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_set(source):
    manifest, split = source / "data/ceb_manifest.jsonl", source / "data/ceb/split_full_v1.json"
    if digest(manifest) != MANIFEST or digest(split) != SPLIT:
        raise ValueError("Please supply the original CEB event set and split.")
    rows = [json.loads(line) for line in manifest.read_text(encoding="utf-8").splitlines()]
    assignment = json.loads(split.read_text(encoding="utf-8"))["assignment"]
    seen = {}
    for row in rows:
        part = "example" if row["parent_id"] == SAMPLE else assignment[row["id"]]
        for field in ("parent_id", "parent_pcm_sha256", "pcm_sha256", "recorder"):
            if seen.setdefault((field, row[field]), part) != part:
                raise ValueError("Leak in source split: " + field)
        row["part"] = part
    return rows


def features(source, rows):
    # Pass decoded PCM to the exact JavaScript feature extractor used on the page.
    with tempfile.TemporaryDirectory() as tmp:
        pcm = Path(tmp) / "clips.bin"
        with pcm.open("wb") as fp:
            for r in rows:
                path = source / r["audio_path"]
                if digest(path) != r["sha256"]:
                    raise ValueError("Clip hash mismatch: " + r["id"])
                x, rate = sf.read(path, dtype="float32", always_2d=True)
                fp.write(struct.pack("<II", len(x), rate))
                fp.write(x.mean(axis=1).astype("<f4").tobytes())
        result = subprocess.check_output(["node", "-e", """
            const fs = require("node:fs"), search = require(process.argv[1])
            const fd = fs.openSync(process.argv[2], "r")
            const head = Buffer.alloc(8)
            while (fs.readSync(fd, head) === 8) {
              const size = head.readUInt32LE(0), rate = head.readUInt32LE(4)
              const x = new Float32Array(size)
              if (fs.readSync(fd, x) !== x.byteLength) throw Error("truncated buffer")
              const a = search.extract(x, rate)
              process.stdout.write(Buffer.from(a.buffer))
            }
            fs.closeSync(fd)
        """, str(HERE / "search.js"), str(pcm)])
    return np.frombuffer(result, dtype="<f4").reshape(len(rows), -1)


NAMES = {
    "Anthus trivialis": "林鹨",
    "Carduelis carduelis": "红额金翅雀",
    "Certhia brachydactyla": "短趾旋木雀",
    "Certhia familiaris": "旋木雀",
    "Chloris chloris": "欧金翅雀",
    "Coccothraustes coccothraustes": "锡嘴雀",
    "Corvus corax": "渡鸦",
    "Cyanistes caeruleus": "蓝山雀",
    "Dendrocopos major": "大斑啄木鸟",
    "Emberiza citrinella": "黄鹀",
    "Erithacus rubecula": "欧亚鸲",
    "Fringilla coelebs": "苍头燕雀",
    "Fringilla montifringilla": "燕雀",
    "Garrulus glandarius": "松鸦",
    "Loxia curvirostra": "红交嘴雀",
    "Parus major": "大山雀",
    "Periparus ater": "煤山雀",
    "Phylloscopus collybita": "叽喳柳莺",
    "Picus canus": "灰头绿啄木鸟",
    "Poecile montanus": "褐头山雀",
    "Poecile palustris": "沼泽山雀",
    "Prunella modularis": "篱岩鹨",
    "Regulus ignicapilla": "火冠戴菊",
    "Regulus regulus": "戴菊",
    "Sitta europaea": "普通鳾",
    "Spinus spinus": "黄雀",
    "Sturnus vulgaris": "紫翅椋鸟",
    "Sylvia atricapilla": "黑顶林莺",
    "Troglodytes troglodytes": "鹪鹩",
    "Turdus iliacus": "白眉歌鸫",
    "Turdus merula": "欧乌鸫",
    "Turdus philomelos": "欧歌鸫",
    "Turdus pilaris": "田鸫",
    "Turdus viscivorus": "槲鸫",
}


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


def encode(x, dtype="<f4"):
    return base64.b64encode(np.asarray(x, dtype=dtype).tobytes()).decode("ascii")


def fit(training_rows, training_features):
    """Project normalized sound descriptors onto two complementary subspaces."""
    if any(r["part"] != "train" for r in training_rows) or len(training_rows) != 1693:
        raise ValueError("Use the 1693 training clips only.")
    species, y = np.unique([r["species"] for r in training_rows], return_inverse=True)
    x = training_features.astype(float)
    mean, scale = x.mean(axis=0), np.maximum(1e-5, x.std(axis=0))
    z = np.clip((x - mean) / scale, -4, 4)
    z[:, 384:] *= 2
    z = unit(z)
    gram = z.T @ z
    target = np.eye(len(species))[y]
    ridge = np.linalg.solve(gram + np.eye(z.shape[1]) * 0.3, z.T @ target)
    principal = np.linalg.eigh(gram)[1][:, ::-1][:, :48]
    # Fix arbitrary eigenvector signs for stable builds across BLAS implementations.
    principal *= np.sign(principal[np.abs(principal).argmax(axis=0), np.arange(48)])
    vectors = unit(np.hstack([unit(z @ ridge), unit(z @ principal)]))
    return {
        "version": 1,
        "acousticDims": 48,
        "names": [{"species": s, "label": NAMES[s]} for s in species],
        "mean": encode(mean),
        "scale": encode(scale),
        "transform": encode(np.hstack([ridge, principal]).T),
        "library": encode(np.rint(vectors * 127), "i1"),
        "classes": encode(y, "u1"),
    }


def evaluate(rows, vectors, public):
    result = subprocess.run(["node", "-e", """
      const fs = require('node:fs')
      require(process.argv[1])
      const { rank } = require(process.argv[2])
      const buf = fs.readFileSync(0)
      const data = new Float32Array(buf.buffer, buf.byteOffset, buf.byteLength / 4)
      for (let i = 0; i < data.length; i += 438) {
        console.log(JSON.stringify(rank(data.subarray(i,i+438)).map(item => item.species)))
      }
    """, str(public / "index.js"), str(HERE / "search.js")],
        input=vectors.astype("<f4").tobytes(), capture_output=True, check=True)
    predicted = [json.loads(line) for line in result.stdout.decode().splitlines()]
    by_part = {}
    for r, candidates in zip(rows, predicted, strict=True):
        group = by_part.setdefault(r["part"], dict(count=0, top1=0, top3=0))
        group["count"] += 1
        group["top1"] += int(r["species"] == candidates[0])
        group["top3"] += int(r["species"] in candidates)
    return by_part


def centroid_validation(rows, vectors):
    """Compare a single centroid per species on the validation set only."""
    train = np.array([r["part"] == "train" for r in rows])
    val = np.array([r["part"] == "validation" for r in rows])
    species, y = np.unique([r["species"] for r in rows], return_inverse=True)
    x = vectors.astype(float)
    z = np.clip((x - x[train].mean(0)) / np.maximum(1e-5, x[train].std(0)), -4, 4)
    means = np.stack([z[train & (y == k)].mean(0) for k in range(len(species))])
    top = np.argsort(-(unit(z[val]) @ unit(means).T), axis=1)[:, :3]
    return dict(count=int(val.sum()), top1=int(np.sum(top[:, 0] == y[val])),
                top3=int(np.sum(np.any(top == y[val, None], axis=1))))


def build(source, output):
    rows = read_set(source)
    vectors = features(source, rows)
    train = [r["part"] == "train" for r in rows]
    index = fit([r for r in rows if r["part"] == "train"], vectors[train])
    output.mkdir(exist_ok=True, parents=True)
    path = output / "index.js"
    path.write_text("// CEB v1.1, XC event descriptors. See docs/鸟鸣检索.md.\n"
                    "globalThis.TJBirdIndex=" + json.dumps(index, ensure_ascii=False,
                    separators=(",", ":"), allow_nan=False) + ";\n", encoding="utf-8", newline="\n")
    example, = [r for r in rows if r["part"] == "example"]
    audio, rate = sf.read(source / example["audio_path"], dtype="int16")
    sf.write(output / "marsh-tit.wav", audio, rate)
    check = [r["part"] != "train" for r in rows]
    report = evaluate([r for r in rows if r["part"] != "train"], vectors[check], output)
    print(json.dumps(dict(index_sha256=digest(path), train=sum(train), results=report,
                          centroid_validation=centroid_validation(rows, vectors)), indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Bird Call Lab folder containing data/ceb")
    parser.add_argument("--out", type=Path, default=HERE)
    args = parser.parse_args()
    build(args.source, args.out.resolve())
