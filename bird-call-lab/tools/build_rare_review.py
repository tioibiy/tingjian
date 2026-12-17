"""Build a local review queue from training soundscapes and separate XC examples."""
from __future__ import annotations

from collections import Counter, defaultdict
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from birdcall.data import dataset_root, load_records, sha256_file, pcm_sha256, write_jsonl

KINDS = {"alarm call": "警戒", "excitement call": "兴奋"}
NAMES = {"Loxia curvirostra": "红交嘴雀", "Troglodytes troglodytes": "鹪鹩",
         "Turdus merula": "乌鸫", "Turdus philomelos": "欧歌鸫",
         "Turdus pilaris": "田鸫", "Sylvia atricapilla": "黑顶林莺"}


def inspect(row, quality, root):
    if row["split"] != "train" or row["annotation_quality"] != quality:
        raise ValueError("Expected training data with the declared annotation quality")
    weak = quality == "weak"
    if weak and (row["types"] or row["species_labels"] != [row["species"]]):
        raise ValueError("A weak clip must have one species and masked training types")
    labels = row["annotated_types"] if weak else row["types"]
    if len(labels) != 1 or labels[0] not in KINDS:
        return None
    path = (root / row["audio_path"]).resolve()
    data = dataset_root(root)
    if not path.is_relative_to(data) or sha256_file(path) != row["sha256"] or pcm_sha256(path) != row["pcm_sha256"]:
        raise ValueError(f"Invalid training audio identity: {row['id']}")
    samples, rate = sf.read(path, always_2d=True)
    if not len(samples) or not np.isfinite(samples).all() or np.ptp(samples) == 0:
        raise ValueError(f"Invalid or silent clip: {row['id']}")
    if rate != row["sample_rate"] or abs(len(samples) - (row["end_seconds"] - row["start_seconds"]) * rate) > 1:
        raise ValueError(f"Clip bounds disagree with the file: {row['id']}")
    item = {k: row[k] for k in ("id", "species", "source_group", "parent_id", "parent_pcm_sha256",
             "parent_sha256", "sha256", "pcm_sha256", "sample_rate", "start_seconds", "end_seconds",
             "license", "url", "recorder", "split", "annotation_quality")}
    item.update(hint=labels[0], name=NAMES.get(row["species"], row["species"]),
                csv_row=row["source_metadata"]["_csv_row"], file=(Path("data") / path.relative_to(data)).as_posix(),
                duration=len(samples) / rate, rms_dbfs=round(float(10*np.log10(np.mean(samples**2))), 2))
    return item


def select(items):
    """Earliest finish first per parent. Interleave species, prioritizing fresh parents."""
    seen, ends, dropped = {}, {}, []
    queues = defaultdict(list)
    for row in sorted(items, key=lambda r: (r["end_seconds"], r["id"])):
        parent = row["parent_pcm_sha256"]
        duplicate = seen.get(row["pcm_sha256"])
        previous = ends.get(parent)
        if duplicate:
            if (duplicate["hint"], duplicate["species"]) != (row["hint"], row["species"]):
                raise ValueError("Duplicate audio with conflicting hints")
            dropped.append(dict(id=row["id"], reason="same_pcm", kept=duplicate["id"]))
        elif previous and previous["end_seconds"] > row["start_seconds"]:
            dropped.append(dict(id=row["id"], reason="parent_overlap", kept=previous["id"]))
        else:
            seen[row["pcm_sha256"]] = ends[parent] = row
            queues[row["species"]].append(row)
    ordered, parents = [], set()
    for fresh in (True, False):
        while True:
            before = len(ordered)
            for species in sorted(queues):
                queue = queues[species]
                for i, item in enumerate(queue):
                    if fresh and item["parent_pcm_sha256"] in parents:
                        continue
                    parents.add(item["parent_pcm_sha256"])
                    ordered.append(dict(queue.pop(i), first_parent=fresh))
                    break
            if len(ordered) == before:
                break
    return ordered, dropped


def coverage(rows):
    def counts(group):
        return {"clips": len(group), "parents": len({r["parent_pcm_sha256"] for r in group}),
                "projects": dict(sorted(Counter(r["source_group"] for r in group).items()))}
    return {**counts(rows), "by_type": {kind: counts([r for r in rows if r["hint"] == kind]) for kind in KINDS},
            "by_species": {sp: counts([r for r in rows if r["species"] == sp]) for sp in sorted({r["species"] for r in rows})}}


def build(output, root=ROOT):
    output, root = output.resolve(), root.resolve()
    sources = {"weak": root / "data/ceb_soundscape_v1/soundscape_train.jsonl",
               "strong": root / "data/ceb_rare_training_v1/added_manifest.jsonl"}
    inputs = {key: {"file": path.relative_to(root).as_posix(), "sha256": sha256_file(path)}
              for key, path in sources.items()}
    weak, refs = ([item for r in load_records(path) if (item := inspect(r, key, root))]
                  for key, path in sources.items())
    if not weak or len({r["id"] for r in weak + refs}) != len(weak + refs):
        raise ValueError("Expected nonempty candidates and distinct identifiers")
    if {r["pcm_sha256"] for r in weak} & {r["pcm_sha256"] for r in refs}:
        raise ValueError("An XC reference duplicates a candidate")
    queue, dropped = select(weak)
    output.mkdir(parents=True, exist_ok=False)
    (output / "audio").mkdir()
    for i, item in enumerate(queue):
        samples, rate = sf.read(root / item["file"], always_2d=True)
        # Keep the peak below -2 dBFS even for impulsive calls.
        gain = min(10**(-22/20) / np.sqrt(np.mean(samples**2)), 10**(-2/20) / np.max(np.abs(samples)))
        dest = output / "audio" / f"{i+1:03d}.flac"
        sf.write(dest, samples * gain, rate, subtype="PCM_16")
        item.update(preview=dest.relative_to(output).as_posix(), preview_sha256=sha256_file(dest),
                    gain_db=round(float(20*np.log10(gain)), 3))
    for ref in refs:
        ref["preview"] = Path(os.path.relpath(root / ref["file"], output)).as_posix()
    write_jsonl(output / "candidates.jsonl", queue)
    write_jsonl(output / "references.jsonl", refs)
    audit = {"schema": "rare-review-v1", "inputs": inputs, "weak": coverage(weak),
             "selected": coverage(queue), "dropped": dropped, "reference_count": len(refs),
             "reference_parents": len({r["parent_id"] for r in refs}),
             "queue_sha256": sha256_file(output / "candidates.jsonl"),
             "references_sha256": sha256_file(output / "references.jsonl"),
             "usage": "Review only. Hints and reviewer decisions stay separate from training labels.",
             "preview": "Gain only, RMS target -22 dBFS, peak limit -2 dBFS. CEB authors, CC BY 4.0.",
             "limitation": "Parent recordings share projects. Individual recordists and birds are unknown."}
    (output / "audit.json").write_text(json.dumps(audit, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    data = json.dumps(dict(queue=queue, refs=refs, audit=audit, kinds=KINDS), ensure_ascii=False, allow_nan=False)
    template = Path(__file__).with_name("rare_review.html").read_text(encoding="utf-8")
    (output / "index.html").write_text(template.replace("/*DATA*/", data.replace("<", "\\u003c")), encoding="utf-8")
    return audit


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "reports/rare_review_v1")
    args = parser.parse_args()
    print(json.dumps(build(args.output)["selected"], ensure_ascii=False, indent=2))
