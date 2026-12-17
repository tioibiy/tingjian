"""Build a traceable FSD50K cat/dog listening queue and reviewed training export.

Prepare is CPU-only and offline by default. --download adds bounded, resumable
official ZIP-range downloads. Export requires explicit per-file human review.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import csv
import hashlib
import html
import io
import json
from pathlib import Path
import shutil
import sys
import tarfile
import urllib.request
import zlib

import numpy as np
from scipy import signal
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from fetch_fsd50k_audio import RangeClient, SplitZip

DATA = ROOT / "data/generation_quality_v3"
REPORT = ROOT / "reports/generation_quality_v3"
ALLOWED = {"Animal", "Domestic_animals_and_pets", "Cat", "Dog", "Meow", "Purr", "Bark", "Growling", "Hiss"}
CALLS = {"Meow": "meowing", "Purr": "purring", "Bark": "barking", "Growling": "growling", "Hiss": "hissing"}
SOURCE = "https://zenodo.org/records/4060432"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".part")
    temporary.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    temporary.replace(path)


def load_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def audit_isolation(rows):
    owners = {}
    for row in rows:
        for kind, value in [("source_id", row["source_id"]), ("author", row["candidate_author_group"]),
                            ("pcm", row.get("source_pcm_sha256"))]:
            if value is None:
                continue
            key = kind, value
            if key in owners and owners[key] != row["split"]:
                raise ValueError(f"Cross-split {kind} overlap: {value}")
            owners[key] = row["split"]
    return {"source_id": 0, "uploader": 0, "exact_pcm": 0}


def metadata_rows(candidate_csv, prior_manifest):
    prior = {r["source_id"]: r for r in load_jsonl(prior_manifest)}
    rows = list(csv.DictReader(candidate_csv.open(encoding="utf-8-sig", newline="")))
    selected, excluded = [], []
    for row in rows:
        labels = set(row["formal_labels"].split("|"))
        animals = labels & {"Cat", "Dog"}
        if not animals:
            continue
        reasons = []
        if len(animals) != 1:
            reasons.append("multiple_target_animals")
        if labels - ALLOWED:
            reasons.append("cooccurring_source_labels")
        if row["license_group"] not in {"CC0", "CC-BY"}:
            reasons.append("license_outside_selection")
        if reasons:
            excluded.append({"source_id": row["source_id"], "split": row["split"], "formal_labels": sorted(labels), "reasons": reasons})
            continue
        animal = next(iter(animals)).lower()
        previous = prior.get(row["source_id"])
        if previous and (previous["split"] != row["split"] or previous["candidate_author_group"] != row["candidate_author_group"]):
            raise ValueError("Existing pilot split changed: " + row["source_id"])
        item = dict(row)
        call_types = sorted(labels & set(CALLS))
        item.update(audio_id="fsd50k-" + row["source_id"], label=animal, call_labels=call_types,
                    candidate_caption=f"A {animal} " + ", ".join(CALLS[c] for c in call_types) + "." if call_types else f"A {animal} vocalizing.",
                    caption_basis="official_weak_labels", source_record_url=SOURCE,
                    source_archive="eval" if row["official_split"] == "eval" else "dev",
                    prior_pilot_member=previous is not None, prior_pilot_split=previous["split"] if previous else None,
                    audio_available=False, manually_verified=False, review_status="pending_human_listening",
                    original_upload_sample_rate=None, original_upload_sample_rate_status="not_provided_in_release_metadata",
                    generative_ai_preference=None, generative_ai_preference_status="not_provided_in_2020_release_metadata")
        selected.append(item)
    audit_isolation(selected)
    return selected, excluded


def choose_downloads(rows, train_quota, validation_quota, seed=20261207):
    """Fixed author round robin, then call-type diversity within each author."""
    result = []
    rank = lambda value: digest(f"{seed}:{value}".encode())
    for animal in ("cat", "dog"):
        for split, quota in (("train", train_quota), ("validation", validation_quota)):
            authors = defaultdict(list)
            for row in rows:
                if row["label"] == animal and row["split"] == split:
                    authors[row["candidate_author_group"]].append(row)
            for group in authors.values():
                group.sort(key=lambda r: (rank("|".join(r["call_labels"])), rank(r["source_id"])))
            names = sorted(authors, key=rank)
            count = 0
            while names and count < quota:
                remaining = []
                for author in names:
                    if count == quota:
                        break
                    result.append(authors[author].pop(0))
                    count += 1
                    if authors[author]:
                        remaining.append(author)
                names = remaining
    return result


def verify_source(raw, entry):
    if len(raw) != entry["uncompressed_size"] or zlib.crc32(raw) & 0xffffffff != entry["crc32"]:
        raise ValueError("Official ZIP size/CRC32 check failed: " + entry["name"])


def analyze_wave(raw):
    audio, rate = sf.read(io.BytesIO(raw), dtype="float32", always_2d=True)
    if len(audio) == 0 or not np.isfinite(audio).all():
        raise ValueError("Empty or nonfinite source waveform")
    mono = audio.mean(axis=1)
    power = mono.astype(np.float64) ** 2
    rms = float(np.sqrt(np.mean(power)))
    peak = float(np.abs(audio).max())
    clip_fraction = float(np.mean(np.abs(audio) >= 0.999))
    freq, spectrum = signal.welch(mono, fs=rate, nperseg=min(len(mono), 4096))
    total = float(spectrum.sum())
    cumulative = np.cumsum(spectrum)
    bandwidth = float(freq[min(np.searchsorted(cumulative, 0.99 * total), len(freq)-1)]) if total else 0.0
    # Whole-recording spectrum is descriptive. Purring naturally has low bandwidth.
    issues = []
    if rate < 32000:
        issues.append("release_rate_below_32khz")
    if len(audio) / rate < 0.3:
        issues.append("duration_below_0.3s")
    if rms < 1e-4:
        issues.append("very_low_rms")
    if clip_fraction > 0.001:
        issues.append("clipping_fraction_above_0.001")
    canonical = f"{rate}:{audio.shape[1]}:".encode() + audio.astype("<f4").tobytes()
    return {"release_sample_rate": rate, "channels": audio.shape[1], "duration_seconds": len(audio)/rate,
            "frames": len(audio), "source_pcm_sha256": digest(canonical), "rms": rms, "peak": peak,
            "dc_offset": float(np.mean(mono)), "clipping_fraction": clip_fraction,
            "energy_fraction_above_4khz": float(spectrum[freq >= 4000].sum()/total) if total else 0.,
            "spectral_energy_99pct_hz": bandwidth, "technical_flags": issues,
            "automatic_technical_checks_passed": not issues}


def render_review(rows, output):
    """Self-contained review interface; audio URLs are relative to this directory."""
    safe_rows = []
    for row in rows:
        if row["split"] == "test":
            continue
        safe_rows.append({k: row[k] for k in ["audio_id", "source_id", "label", "split", "sha256", "source_pcm_sha256",
                                              "duration_seconds", "candidate_caption", "technical_flags", "audio_relpath", "author", "call_labels"]})
    payload = json.dumps(safe_rows, ensure_ascii=False).replace("<", "\\u003c")
    page = '''<!doctype html><meta charset="utf-8"><title>猫狗素材核听</title>
<style>body{font:16px system-ui;max-width:960px;margin:30px auto;background:#f6f7f9;color:#172333}article{background:white;padding:20px;margin:18px 0;border:1px solid #ddd;border-radius:12px}textarea{width:96%;height:70px}input,select,button{font:inherit;margin:6px;padding:6px}audio{display:block;width:100%;margin:14px 0}small{color:#566}h1{font-size:26px}</style>
<h1>猫狗素材核听</h1><p>试听每条录音，确认目标叫声与音质。训练描述填写实际听到的内容。保留片段的起止时间应覆盖所写描述。测试划分保留在评估清单。</p>
<p>审核结果随导出文件保存。点击导出后，用命令行 export 导入。质量门槛为自然度至少 4 分，人声和音乐污染均为 0，且已确认目标动物。每次修改会保存在当前浏览器。</p>
<button id="save">导出审核结果</button><span id="progress"></span><main id="items"></main>
<script>const rows=PAYLOAD;const key='generation-quality-v3-review';let decisions={};try{decisions=JSON.parse(localStorage.getItem(key)||'{}')}catch(e){}const current=new Map(rows.map(r=>[r.audio_id,r.sha256]));decisions=Object.fromEntries(Object.entries(decisions).filter(([id,r])=>current.has(id)&&r.source_sha256===current.get(id)));
const el=(tag,text)=>{let e=document.createElement(tag);if(text)e.textContent=text;return e};
function saveLocal(){try{localStorage.setItem(key,JSON.stringify(decisions))}catch(e){}document.getElementById('progress').textContent=Object.keys(decisions).length+' / '+rows.length+' 条已记录'}
for(const row of rows){const box=el('article');box.append(el('h2',row.audio_id+' · '+row.label+' · '+row.split));box.append(el('small','上传者 '+row.author+'，时长 '+row.duration_seconds.toFixed(2)+' 秒。标签 '+row.call_labels.join(', ')));const audio=el('audio');audio.controls=true;audio.preload='none';audio.src=row.audio_relpath;box.append(audio);box.append(el('p','自动检查 '+(row.technical_flags.join(', ')||'通过')+'。待核听描述 '+row.candidate_caption));
const old=decisions[row.audio_id]?.source_sha256===row.sha256?decisions[row.audio_id]:{};
const state={audio_id:row.audio_id,source_sha256:row.sha256,decision:'pending',target_confirmed:false,observed_animal:'',call_type:'',naturalness:'',speech_contamination:'',music_contamination:'',start_seconds:0,end_seconds:Math.min(row.duration_seconds,5),caption:'',reviewer:'',...old};
function field(name,label,type,options){const wrap=el('label',label);const input=el(options?'select':type==='textarea'?'textarea':'input');if(options){for(const [value,text] of options){const op=el('option',text);op.value=value;input.append(op)}}else input.type=type;if(type==='number'){input.step='0.01';input.min='0'}input.value=String(state[name]);input.onchange=()=>{state[name]=type==='number'?(input.value===''?'':Number(input.value)):name==='target_confirmed'?input.value==='true':input.value;state.reviewed_at=new Date().toISOString();decisions[row.audio_id]={...state};saveLocal()};wrap.append(input);box.append(wrap)}
field('decision','结论 ','text',[['pending','待核听'],['accept','保留'],['reject','剔除']]);field('observed_animal','听到的动物 ','text',[['','待填写'],['cat','猫'],['dog','狗'],['other','其他或混合']]);field('target_confirmed','目标动物确认 ','text',[['false','待确认'],['true','已确认']]);field('call_type','叫声类型 ','text');box.append(el('br'));field('naturalness','自然度 1–5 ','number');field('speech_contamination','人声污染 0–3 ','number');field('music_contamination','音乐污染 0–3 ','number');box.append(el('br'));field('start_seconds','片段起点 ','number');field('end_seconds','片段终点 ','number');field('reviewer','审核人 ','text');box.append(el('br'));field('caption','英文声音描述 ','textarea');document.getElementById('items').append(box)}
document.getElementById('save').onclick=()=>{const blob=new Blob([JSON.stringify({schema:'generation-quality-human-review-v3',reviews:Object.values(decisions)},null,2)],{type:'application/json'});const a=el('a');a.href=URL.createObjectURL(blob);a.download='human_reviews.json';a.click();URL.revokeObjectURL(a.href)};saveLocal();</script>'''.replace("PAYLOAD", payload)
    (output / "review.html").write_text(page, encoding="utf-8")


def prepare(args):
    output, report = args.output.resolve(), args.report.resolve()
    output.mkdir(parents=True, exist_ok=True)
    report.mkdir(parents=True, exist_ok=True)
    candidates, excluded = metadata_rows(args.candidates, args.prior_manifest)
    write_jsonl(output / "metadata_candidates.jsonl", candidates)
    write_jsonl(report / "metadata_exclusions.jsonl", excluded)
    # Reuse authenticated central-directory cache, with cached_range hash checks.
    cache = output / "archive_index"
    cache.mkdir(exist_ok=True)
    for path in args.index_cache.glob("*"):
        target = cache / path.name
        if not target.exists():
            shutil.copyfile(path, target)
    client = RangeClient(args.max_download_mib * 1024 * 1024 if args.download else 0, args.timeout, args.use_proxy)
    archives = {name: SplitZip(name, client, cache) for name in ("dev", "eval")}
    by_id = {r["source_id"]: r for r in candidates}
    local = {}
    if args.local_tar.exists():
        with tarfile.open(args.local_tar) as archive:
            for member in archive.getmembers():
                source_id = Path(member.name).stem
                if member.isfile() and source_id in by_id:
                    raw = archive.extractfile(member).read()
                    verify_source(raw, archives[by_id[source_id]["source_archive"]].member(source_id))
                    local[source_id] = raw
    selected = choose_downloads(candidates, args.train_per_animal, args.validation_per_animal)
    plan = {r["source_id"]: r for r in selected}
    for source_id in local:
        plan[source_id] = by_id[source_id]
    plan_rows = list(plan.values())
    write_jsonl(output / "download_plan.jsonl", plan_rows)
    available, failures = [], []
    network_ready = args.download
    if args.download:
        try:
            client.get(archives["dev"].url(None), None, 32)
        except Exception as exc:
            network_ready = False
            failures.append({"stage": "network_preflight", "error": str(exc)})
    def get_one(row):
        source_id = row["source_id"]
        entry = archives[row["source_archive"]].member(source_id)
        path = output / "audio" / (source_id + ".wav")
        if path.exists():
            raw, origin = path.read_bytes(), "verified_local_cache"
        elif source_id in local:
            raw, origin = local[source_id], "existing_annotation_source_tar"
        elif network_ready and row["split"] != "test":
            if entry["uncompressed_size"] > 6 * 1024 * 1024:
                raise ValueError("Member exceeds 6 MiB limit")
            raw, origin = archives[row["source_archive"]].extract(entry), "official_zip_range_download"
        else:
            return None
        verify_source(raw, entry)
        technical = analyze_wave(raw)
        path.parent.mkdir(exist_ok=True)
        if not path.exists():
            temporary = path.with_suffix(".wav.part")
            temporary.write_bytes(raw)
            temporary.replace(path)
        item = dict(row)
        item.update(technical)
        item.update(audio_available=True, source_pcm_sha256=technical["source_pcm_sha256"],
                    path=str(path), audio_relpath=path.relative_to(output).as_posix(), sha256=digest(raw),
                    source_bytes=len(raw), availability_origin=origin, source_archive_member=entry["name"],
                    source_zip_crc32=f"{entry['crc32']:08x}", source_zip_crc32_verified=True,
                    source_zip_compressed_bytes=entry["compressed_size"],
                    full_archive_checksum_verified=False,
                    attribution=f"{row['title']} by {row['author']}; {row['source_url']}; {row['license_url']}")
        return item
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {executor.submit(get_one, row): row for row in plan_rows}
        for future in as_completed(futures):
            row = futures[future]
            try:
                item = future.result()
                if item:
                    available.append(item)
                    write_jsonl(output / "download_checkpoint.jsonl", sorted(available, key=lambda r: int(r["source_id"])))
            except Exception as exc:
                failures.append({"source_id": row["source_id"], "stage": "fetch_or_analyze", "error": str(exc)})
    available.sort(key=lambda r: int(r["source_id"]))
    audit_isolation(available)
    write_jsonl(output / "available_candidates.jsonl", available)
    groups = defaultdict(list)
    for row in available:
        groups[row["source_pcm_sha256"]].append(row["audio_id"])
    duplicates = [ids for ids in groups.values() if len(ids) > 1]
    render_review(available, output)
    for split in ("train", "validation", "test"):
        write_jsonl(output / (split + "_review_queue.jsonl"), [r for r in available if r["split"] == split])
    # This manifest is for import after human review; automatic candidates never
    # silently turn into training examples.
    if not (output / "reviewed_training.jsonl").exists():
        write_jsonl(output / "reviewed_training.jsonl", [])
    counts = lambda rows: dict(Counter(r["label"] + "/" + r["split"] for r in rows))
    prior_export = load_jsonl(output / "reviewed_combined.jsonl") if (output / "reviewed_combined.jsonl").exists() else []
    current_sources = {r["audio_id"]: r["sha256"] for r in available}
    prior_export_current = [r for r in prior_export if current_sources.get(r["audio_id"]) == r.get("source_sha256")]
    summary = {
        "schema": "generation-quality-data-v3", "created_utc": datetime.now(timezone.utc).isoformat(),
        "status": "prepared_for_human_listening", "metadata_candidates": len(candidates),
        "metadata_counts": counts(candidates), "metadata_excluded": len(excluded),
        "planned_files": len(plan_rows), "planned_counts": counts(plan_rows),
        "available_files": len(available), "available_counts": counts(available),
        "available_seconds_by_animal_split": {key: sum(r["duration_seconds"] for r in available if r["label"] + "/" + r["split"] == key) for key in counts(available)},
        "downloaded_this_invocation": sum(r["availability_origin"] == "official_zip_range_download" for r in available),
        "network_bytes_received": client.bytes_received,
        "missing_planned_audio": [r["source_id"] for r in plan_rows if r["source_id"] not in {a["source_id"] for a in available}],
        "technical_pass_count": sum(r["automatic_technical_checks_passed"] for r in available),
        "unique_uploaders_by_animal_split": {key: len({r["candidate_author_group"] for r in candidates if r["label"] + "/" + r["split"] == key}) for key in counts(candidates)},
        "call_labels_by_animal_split": {key: dict(Counter(c for r in candidates if r["label"] + "/" + r["split"] == key for c in r["call_labels"])) for key in counts(candidates)},
        "planned_compressed_bytes": sum(archives[r["source_archive"]].member(r["source_id"])["compressed_size"] for r in plan_rows),
        "available_prior_pilot_records": sum(r["prior_pilot_member"] for r in available),
        "technical_flags": {r["audio_id"]: r["technical_flags"] for r in available if r["technical_flags"]},
        "manually_reviewed_count": len(prior_export_current),
        "training_ready_count": sum(r["split"] == "train" for r in prior_export_current),
        "human_review_count_scope": "accepted records with current source hash; rejected decisions remain in the human review export",
        "stale_prior_export_ids": [r["audio_id"] for r in prior_export if r not in prior_export_current],
        "exact_pcm_duplicate_groups": duplicates, "cross_split_overlap": audit_isolation(available),
        "near_duplicate_review": "pending", "failures": failures,
        "source_metadata_sha256": digest(args.candidates.read_bytes()),
        "prior_pilot_manifest_sha256": digest(args.prior_manifest.read_bytes()),
        "available_manifest_sha256": digest((output / "available_candidates.jsonl").read_bytes()) if available else None,
        "selection_policy": "Existing uploader split preserved; single cat/dog category and animal-call labels only; uploader round robin; no evaluation audio download",
        "quality_policy": "Technical checks create listening priorities; human review gates training export",
        "spectrum_policy": "Spectral bandwidth is descriptive; low-frequency purring remains eligible",
        "sample_rate_policy": "Preserve release waveform at its native rate; historical uploader sample rate remains unknown",
        "source_record_url": SOURCE,
    }
    write_json(report / "preparation.json", summary)
    write_json(report / "network_requests.json", client.requests)
    print(json.dumps({k: summary[k] for k in ["metadata_counts", "planned_counts", "available_counts", "technical_pass_count", "downloaded_this_invocation", "failures"]}, ensure_ascii=False, indent=2))
    return summary


def approved_crop(row, review):
    if review.get("source_sha256") != row["sha256"]:
        raise ValueError("Review source hash mismatch: " + row["audio_id"])
    if review.get("decision") != "accept":
        return None
    if row["split"] == "test":
        raise ValueError("Test recordings stay in the evaluation manifest")
    if review.get("target_confirmed") is not True:
        raise ValueError("Human animal confirmation required")
    if review.get("observed_animal") != row["label"] or not review.get("call_type", "").strip():
        raise ValueError("Observed animal and call type required")
    if type(review.get("naturalness")) not in (int, float) or not 4 <= review["naturalness"] <= 5:
        raise ValueError("Naturalness must be 4 or 5")
    if any(type(review.get(key)) not in (int, float) or review[key] != 0 for key in ("speech_contamination", "music_contamination")):
        raise ValueError("Clean cohort requires human-rated zero speech/music contamination")
    if not row["automatic_technical_checks_passed"]:
        raise ValueError("Source has unresolved technical flags")
    caption = review.get("caption", "").strip()
    if len(caption) < 8 or not review.get("reviewer", "").strip() or not review.get("reviewed_at"):
        raise ValueError("Caption, reviewer and review timestamp required")
    start, end = float(review["start_seconds"]), float(review["end_seconds"])
    if not np.isfinite([start, end]).all() or not 0 <= start < end <= row["duration_seconds"] + 1e-6 or end - start > 5.000001 or end-start < .3:
        raise ValueError("Reviewed crop must fit source and span 0.3 to 5 seconds")
    return start, end, caption


def export_reviewed(args):
    output = args.output.resolve()
    rows = load_jsonl(output / "available_candidates.jsonl")
    by_id = {r["audio_id"]: r for r in rows}
    reviews = json.loads(args.reviews.read_text(encoding="utf-8"))["reviews"]
    if len({r["audio_id"] for r in reviews}) != len(reviews):
        raise ValueError("Duplicate human review IDs")
    pending = []
    for review in reviews:
        if review["audio_id"] not in by_id:
            raise ValueError("Unknown reviewed audio ID")
        row = by_id[review["audio_id"]]
        crop = approved_crop(row, review)
        if crop:
            pending.append((row, review, crop))
    # Validate every source before publishing any derivatives. Content-addressed
    # derivative names preserve earlier exports when a later invocation fails.
    seen_pcm = set()
    audit_isolation([row for row, _, _ in pending])
    for row, _, _ in pending:
        if digest(Path(row["path"]).read_bytes()) != row["sha256"]:
            raise ValueError("Source changed since listening: " + row["audio_id"])
        if row["source_pcm_sha256"] in seen_pcm:
            raise ValueError("Duplicate decoded source in reviewed cohort")
        seen_pcm.add(row["source_pcm_sha256"])
    accepted = []
    for row, review, (start, end, caption) in pending:
        raw = Path(row["path"]).read_bytes()
        if digest(raw) != row["sha256"]:
            raise ValueError("Source changed since listening: " + row["audio_id"])
        audio, rate = sf.read(io.BytesIO(raw), dtype="float32", always_2d=True)
        clip = audio[round(start*rate):round(end*rate)]
        if rate != 44100:
            from math import gcd
            divisor = gcd(rate, 44100)
            clip = signal.resample_poly(clip, 44100//divisor, rate//divisor, axis=0)
        if clip.shape[1] == 1:
            clip = np.repeat(clip, 2, axis=1)
        elif clip.shape[1] != 2:
            clip = np.repeat(clip.mean(axis=1, keepdims=True), 2, axis=1)
        encoded = io.BytesIO()
        sf.write(encoded, clip, 44100, format="WAV", subtype="FLOAT")
        derivative = encoded.getvalue()
        crop_quality = analyze_wave(derivative)
        if not crop_quality["automatic_technical_checks_passed"]:
            raise ValueError("Reviewed crop fails technical checks: " + row["audio_id"] + " " + ", ".join(crop_quality["technical_flags"]))
        derivative_hash = digest(derivative)
        path = output / "reviewed_audio" / (row["audio_id"] + "_" + derivative_hash[:20] + ".wav")
        path.parent.mkdir(exist_ok=True)
        if path.exists() and digest(path.read_bytes()) != derivative_hash:
            raise ValueError("Derivative name collision")
        path.write_bytes(derivative)
        item = dict(row)
        quality_fields = ("rms", "peak", "dc_offset", "clipping_fraction", "energy_fraction_above_4khz", "spectral_energy_99pct_hz")
        source_quality = {key: item.pop(key) for key in quality_fields if key in item}
        item.update(source_path=row["path"], source_sha256=row["sha256"], path=str(path), sha256=derivative_hash,
                    audio_relpath=path.relative_to(output).as_posix(), sample_rate=44100, channels=2,
                    source_frames=len(audio), source_channels=audio.shape[1], source_duration_seconds=len(audio)/rate,
                    frames=len(clip), duration_seconds=len(clip)/44100, crop_start_seconds=start, crop_end_seconds=end,
                    prompt=caption, prompt_source="human_listening_review", manually_verified=True,
                    review_status="accepted", human_review=review, gain_applied=1.0,
                    source_quality=source_quality, crop_quality=crop_quality)
        accepted.append(item)
    audit_isolation(accepted)
    train = [r for r in accepted if r["split"] == "train"]
    validation = [r for r in accepted if r["split"] == "validation"]
    write_jsonl(output / "reviewed_training.jsonl", train)
    write_jsonl(output / "reviewed_validation.jsonl", validation)
    write_jsonl(output / "reviewed_combined.jsonl", accepted)
    for animal in ("cat", "dog"):
        write_jsonl(output / ("reviewed_" + animal + ".jsonl"), [r for r in accepted if r["label"] == animal])
    # Current trainer shuffles uniformly, so this separate manifest implements
    # exact class balance without requiring a weighted-sampler integration.
    minimum = min(sum(r["label"] == animal for r in train) for animal in ("cat", "dog"))
    balanced = []
    for animal in ("cat", "dog"):
        balanced.extend(sorted([r for r in train if r["label"] == animal], key=lambda r: digest(r["audio_id"].encode()))[:minimum])
    write_jsonl(output / "reviewed_balanced.jsonl", balanced + validation)
    # Equal per-animal draw probabilities; duplicates are not materialized.
    classes = Counter(r["label"] for r in train)
    weights = {r["audio_id"]: 1/len(classes)/classes[r["label"]] for r in train}
    write_json(output / "balanced_sampling.json", {"policy": "uniform_animal_then_uniform_record", "weights": weights})
    write_json(args.report / "reviewed_export.json", {"train": len(train), "validation": len(validation), "counts": dict(classes),
                "human_reviews_sha256": digest(args.reviews.read_bytes()), "cross_split_overlap": audit_isolation(accepted)})
    print(json.dumps({"train": len(train), "validation": len(validation), "counts": dict(classes)}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "export"])
    parser.add_argument("--output", type=Path, default=DATA)
    parser.add_argument("--report", type=Path, default=REPORT)
    parser.add_argument("--candidates", type=Path, default=ROOT / "reports/fsd50k_candidate_split.csv")
    parser.add_argument("--prior-manifest", type=Path, default=ROOT / "reports/fsd50k_downloaded_candidates.jsonl")
    parser.add_argument("--index-cache", type=Path, default=ROOT / "data/annotation_backgrounds_v1/archive_index")
    parser.add_argument("--local-tar", type=Path, default=ROOT / "data/annotation_source_subset_v1.tar")
    parser.add_argument("--train-per-animal", type=int, default=100)
    parser.add_argument("--validation-per-animal", type=int, default=20)
    parser.add_argument("--max-download-mib", type=int, default=256)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--timeout", type=float, default=12)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--use-proxy", action="store_true")
    parser.add_argument("--reviews", type=Path)
    args = parser.parse_args()
    if min(args.train_per_animal, args.validation_per_animal) < 0 or not 1 <= args.workers <= 8:
        parser.error("Quotas must be nonnegative and workers must be 1 to 8")
    if args.action == "export":
        if args.reviews is None:
            parser.error("export requires --reviews")
        export_reviewed(args)
    else:
        prepare(args)


if __name__ == "__main__":
    main()
