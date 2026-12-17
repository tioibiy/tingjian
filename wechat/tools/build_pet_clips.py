"""Build the private-preview listening shelf from the project's original recordings."""
import argparse
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import soundfile as sf
from scipy.signal import butter, resample_poly, sosfilt


ROOT = Path(__file__).resolve().parents[2]
DEMO = ROOT / "wechat/miniprogram/demo"
CATS = ROOT / "animal-sound-studio/reports/cat_emotion_sources/CAT_SOUND_DB_SAMPLES.zip"
SCENES = ROOT / "reports/annotation_benchmark_v1"
RATE = 24000

# Keep the original dataset categories separate from the recordists' observations.
CAT_SELECTION = [
    ("happy", "Happy", "cat_", [4, 8, 9, 18]),
    ("rest", "Resting", "cat_coll0", [107, 108, 109]),
    ("hunt", "HuntingMind", "car_extcoll0", [328, 326, 330]),
]
DOG_SELECTION = {
    "Low": {"shiba": [287, 209, 458], "husky": [204, 483, 216]},
    "Medium": {"shiba": [423, 428, 210], "husky": [416, 301, 313]},
    "High": {"shiba": [49, 22, 227], "husky": [413, 159, 448]},
}
SCENE_SELECTION = [
    ("cat", "165105", "听到铃声跑来", 2.55, 4.95, 80),
    ("cat", "47618", "Moto 等着开饭", 2.20, 4.15, 195),
    ("cat", "425182", "闻到鱼香", 6.55, 8.47, 195),
    ("dog", "72538", "等主人带它散步", 1.95, 3.64, 75),
    ("dog", "128042", "阿拉斯加犬 Igor 等晚饭", 3.32, 4.92, 75),
]


def rows(file, field):
    with file.open(encoding="utf-8") as stream:
        return {row[field]: row for row in map(json.loads, stream)}


def sources(dogs):
    with ZipFile(CATS) as archive:
        for group, category, prefix, selection in CAT_SELECTION:
            for n, original in enumerate(selection, 1):
                member = f"CAT_SOUND_DB_SAMPLES/{category}/{prefix}{original}.mp3"
                yield (dict(id=f"cat-{group}-{original}", animal="cat", group=group,
                            title=f"猫咪 · {n:02d}", ref=Path(member).stem),
                       archive.read(member), dict(member=member, label=category,
                            author="Yagya Raj Pandeya", url="https://zenodo.org/records/4724180",
                            license="academic research"), None, 0)
    manifest = rows(dogs / "clean_manifest.jsonl", "audio_id")
    for level, breeds in DOG_SELECTION.items():
        for breed, ids in breeds.items():
            for n, original in enumerate(ids, 1):
                key = f"{breed}_train_{original:05}"
                r = manifest[key]
                if (r["arousal"], r["valence"], r["breed"], r["split"]) != (level, "Positive", breed, "train"):
                    raise ValueError(f"Unexpected labels for {key}")
                name = "柴犬" if breed == "shiba" else "哈士奇"
                yield (dict(id=f"{breed}-{original}", animal="dog", group=level.lower(), breed=breed,
                            title=f"{name} · {n:02d}", ref=key),
                       (dogs / r["member"]).read_bytes(), dict(member=r["member"],
                           label=level + " / Positive", author="Tuan M. Dang et al.",
                           url=r["source_url"], license=r["license"], license_url=r["license_url"],
                           sha256=r["file_sha256"]), None, 0)
    scenes = rows(SCENES / "sources.jsonl", "source_id")
    for kind, key, label, start, end, highpass in SCENE_SELECTION:
        r = scenes[key]
        yield (dict(id=f"scene-{key}", animal=kind, group="daily", title=label, ref=key,
                    by=r["author"], license="CC0" if r["license"] == "CC0" else "CC BY 3.0",
                    url=r["source_url"]),
               (SCENES / "sources" / f"{key}.wav").read_bytes(), dict(member=key,
                  label=r["title"], author=r["author"], url=r["source_url"],
                  license=r["license"], license_url=r["license_url"], sha256=r["audio_sha256"]),
               [start, end], highpass)


def encode(raw, bounds, highpass):
    samples, rate = sf.read(io.BytesIO(raw), always_2d=True)
    mono = samples.mean(1)
    if bounds:
        mono = mono[round(bounds[0]*rate):round(bounds[1]*rate)]
    if highpass:
        mono = sosfilt(butter(4, highpass, "highpass", fs=rate, output="sos"), mono)
    x = resample_poly(mono - mono.mean(), RATE, rate)
    if not np.isfinite(x).all() or np.max(np.abs(x)) < 1e-4:
        raise ValueError("Empty or invalid audio")
    ramp = np.sin(np.linspace(0, np.pi / 2, int(.035 * RATE))) ** 2
    x[:len(ramp)] *= ramp
    x[-len(ramp):] *= ramp[::-1]
    # Equalize the louder syllables, rather than boosting clips with longer pauses.
    frames = x[:len(x)//480 * 480].reshape(-1, 480)
    level = np.percentile(np.sqrt(np.mean(frames**2, axis=1)), 90)
    x *= min(.30 / np.max(np.abs(x)), .056 / max(level, 1e-6))
    buf = io.BytesIO()
    sf.write(buf, x, RATE, format="MP3", subtype="MPEG_LAYER_III",
             bitrate_mode="CONSTANT", compression_level=.7)
    decoded, rate = sf.read(io.BytesIO(buf.getvalue()))
    # MPEG-2 Layer III frames have 576 samples. Include encoder delay and end padding.
    if rate != RATE or abs(len(decoded)-len(x)) > 3 * 576 or not 0.01 < abs(decoded).max() < .40:
        raise ValueError("Failed decoded duration or peak check")
    levels = np.array([np.sqrt(np.mean(w*w)) for w in np.array_split(decoded, 36)])
    bars = np.maximum(6, np.rint(100 * np.sqrt(levels / levels.max()))).astype(int)
    return buf.getvalue(), round(len(decoded)/RATE, 3), bars.tolist()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dog-root", type=Path, default=ROOT / "data/emotionalcanines_research")
    args = parser.parse_args()
    tracks, provenance, files = [], [], {}
    for track, raw, source, bounds, highpass in sources(args.dog_root):
        digest = hashlib.sha256(raw).hexdigest()
        if source.setdefault("sha256", digest) != digest:
            raise ValueError(f"Original differs from recording manifest: {track['id']}")
        mp3, duration, bars = encode(raw, bounds, highpass)
        name = "pet-" + track["id"] + ".mp3"
        files[name] = mp3
        tracks.append(dict(**track, path="/demo/" + name, duration=duration, bars=bars))
        provenance.append(dict(**source, file=name, excerpt_seconds=bounds, highpass_hz=highpass,
                               mp3_sha256=hashlib.sha256(mp3).hexdigest()))
    if len(files) != len(tracks) or len(set(files.values())) != len(files):
        raise ValueError("Duplicate output")
    for name, data in files.items():
        (DEMO / name).write_bytes(data)
    (DEMO / "petTracks.js").write_text("// Generated by wechat/tools/build_pet_clips.py\nmodule.exports = " +
        json.dumps(tracks, ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf-8", newline="\n")
    (ROOT / "wechat/tools/pet_sources.json").write_text(
        json.dumps(provenance, ensure_ascii=False, indent=2)+"\n", encoding="utf-8", newline="\n")
    print(f"{len(files)} clips, {sum(t['duration'] for t in tracks):.2f} s, {sum(map(len,files.values()))} bytes")


if __name__ == "__main__":
    main()
