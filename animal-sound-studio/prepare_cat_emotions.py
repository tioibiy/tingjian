"""A separately labelled pilot from the author's 50 public cat samples."""
from collections import Counter, defaultdict
import hashlib
import io
import json
import math
from pathlib import Path
import sys
import zipfile

import numpy as np
from scipy.signal import resample_poly
import soundfile as sf

from conditions import CAT_EMOTIONS, caption, condition_id

STUDIO = Path(__file__).resolve().parent
ROOT = STUDIO.parent
sys.path.insert(0, str(ROOT / "src"))
from animal_voice.common import file_hash, write_json


def main():
    source = STUDIO / "reports/cat_emotion_sources/CAT_SOUND_DB_SAMPLES.zip"
    if hashlib.md5(source.read_bytes()).hexdigest() != "1254bc5b483690df6cedc19d3051fd72":
        raise ValueError("Publisher sample archive checksum mismatch")
    output = STUDIO / "data/cat_emotion_pilot_v1"
    if output.exists():
        raise FileExistsError("Preserve the existing frozen pilot")
    output.mkdir(parents=True)
    (output / "audio").mkdir()
    rows, group = [], defaultdict(list)
    with zipfile.ZipFile(source) as archive:
        for member in archive.infolist():
            if member.is_dir():
                continue
            name = member.filename.split("/")[1]
            if name not in CAT_EMOTIONS:
                raise ValueError("Unexpected source label")
            raw = archive.read(member)
            wave, rate = sf.read(io.BytesIO(raw), dtype="float32", always_2d=True)
            mono = wave.mean(axis=1)
            if not np.isfinite(mono).all() or len(mono) < .2 * rate:
                raise ValueError("Invalid pilot audio")
            checksum = hashlib.sha256(raw).hexdigest()
            pcm = hashlib.sha256(str(rate).encode()+b"\0"+mono.astype("<f4").tobytes()).hexdigest()
            condition = {"animal": "cat", "emotion": name}
            identity = "cat_emo_" + name + "_" + checksum[:12]
            width = min(5 * rate, len(mono))
            start = (len(mono)-width)//2
            divisor = math.gcd(rate,44100)
            clip = resample_poly(mono[start:start+width],44100//divisor,rate//divisor).astype(np.float32)
            destination = output / "audio" / (identity + ".wav")
            sf.write(destination, np.repeat(clip[:, None],2,axis=1),44100,subtype="FLOAT")
            row = {"audio_id":identity, "path":str(destination), "relative_path":destination.relative_to(output).as_posix(),
                   "sha256":file_hash(destination), "source_sha256":checksum, "source_pcm_sha256":pcm,
                   "source_group":None, "label":"cat", "condition":condition, "condition_id":condition_id(condition),
                   "prompt":caption(condition), "license":"Academic research purpose only; Zenodo metadata CC-BY-4.0",
                   "source":{"dataset":"Cat Sound Classification Dataset V2 public samples", "url":"https://zenodo.org/records/4724180",
                             "member":member.filename, "author":"Yagya Raj Pandeya", "identity_unavailable":True},
                   "source_duration_seconds":len(mono)/rate, "crop_start_seconds":start/rate,
                   "duration_seconds":len(clip)/44100, "sample_rate":44100, "channels":2,
                   "subjective_emotion_ground_truth":False}
            rows.append(row); group[name].append(row)
    if len(rows)!=50 or set(group)!=set(CAT_EMOTIONS) or any(len(v)!=5 for v in group.values()):
        raise ValueError("Source sample counts differ from inspected inventory")
    if len({r['source_pcm_sha256'] for r in rows}) != len(rows):
        raise ValueError("Exact source duplicates require a new grouped protocol")
    for values in group.values():
        for i,row in enumerate(sorted(values,key=lambda r:r['source_sha256'])):
            row['split'] = 'validation' if i==0 else 'train'
    manifest = output / 'manifest.jsonl'
    manifest.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows),encoding='utf-8')
    protocol = {"schema":"cat-emotion-source-label-pilot-v1", "status":"frozen_before_training",
        "manifest_sha256":file_hash(manifest), "source_archive_sha256":file_hash(source),
        "counts":{"train":40,"validation":10,"test":0}, "train_counts":dict(Counter(r['condition_id'] for r in rows if r['split']=='train')),
        "validation_panel_ids":[r['audio_id'] for r in rows if r['split']=='validation'],
        "validation_noise_seed":20261102,"evaluation_seeds":[101,211],"training_seed":20261102,
        "label_semantics":"Original author-assigned mixed emotion/behavior categories; psychological states unverified",
        "full_dataset_access":"Author-linked Google Drive URL returned HTTP 404 on 2026-11-09; only public 50-sample archive used",
        "limitations":["Only 50 clips: 4 train and 1 validation per class, no test set.",
            "Individual, recording and source-video identities are absent; no identity-isolated generalization claim.",
            "Category names mix emotion and behavior; retain original source labels, no subjective animal-state claims.",
            "This pilot is separate from CatMeows; its labels are never inferred from B/F/I contexts.",
            "No automatic emotion-accuracy proxy is available for these labels; blind listening remains uncompleted."]}
    write_json(output/'protocol.json',protocol)
    print(json.dumps(protocol,ensure_ascii=False,indent=2))


if __name__=='__main__':
    main()
