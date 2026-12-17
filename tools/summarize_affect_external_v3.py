"""Build a bounded, evidence-linked candidate survey. No inference or relabeling."""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "data/affect_external_v3/source_evidence"
OUT = ROOT / "reports/affect_external_v3"


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def artifact(path):
    path = Path(path)
    return {"path": str(path.relative_to(ROOT)), "bytes": path.stat().st_size,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def candidate(identifier, title, urls, labels, identities, access, decision, reasons, evidence=(), **extra):
    return {"id": identifier, "title": title, "official_urls": urls,
        "original_labels": labels, "identity_evidence": identities, "access_status": access,
        "decision": decision, "reasons": reasons, "evidence_artifacts": [artifact(EVIDENCE / name) for name in evidence],
        "approved_for_original_task_external_accuracy": False,
        "arousal_valence_or_context_mapping": None, "split_assignment": None,
        "inference_performed": False, "training_performed": False, **extra}


def main():
    audit = load(OUT / "dog_play_pant_audit.json")
    cat_tree = load(EVIDENCE / "aster-droide_feline-age-prediction_tree.json")
    originals = [r for r in cat_tree["tree"] if r["path"].startswith("dataset/raw_audio/AudioCropped/") and r["path"].endswith(".wav")]
    candidates = [
        candidate("dog_play_pant", "Dog play pant: annotated dog-human social play", ["https://zenodo.org/records/18972388"],
            {"context": ["Dog-human social play"], "sound_types": [r["label"] for r in audit["label_summary"] if r["tier"] == "calls"], "arousal": None, "valence": None},
            {"dogs": 17, "sessions": 30, "owner_id": False, "source_video_id": False, "dog_id_and_session_verified_against_filename": True,
             "breeds": audit["breeds"], "husky_or_shiba": False},
            "all 30 original WAV sessions and annotations downloaded; published MD5 and member CRC verified",
            "audited_candidate_only_original_emotion_task_incompatible",
            ["No three-level arousal/valence annotations; play context is not a Positive label.",
             "No Husky/Shiba; no owner identifiers; no new task or split created.",
             "Native exact duplicate checks passed, but resampled/near-copy and original-dog identity independence remain unresolved."],
            license=audit["license"], audit_report=artifact(OUT / "dog_play_pant_audit.json"),
            actual_audio_seconds=audit["actual_duration_seconds"]),
        candidate("feline_age", "Feline age prediction (van Toor et al., 2025)",
            ["https://www.nature.com/articles/s41598-025-17986-z", "https://github.com/aster-droide/feline-age-prediction"],
            {"main_target": "age; kitten/adult/senior", "paper_notes_some_contexts": ["vets visits", "food", "attention", "door"], "verified_three_context_labels": False},
            {"paper_reports_cat_id": True, "filename_cat_id_tokens_observed": len({re.search(r"\d{3}[A-Z]", Path(r["path"]).name)[0] for r in originals}),
             "token_count_is_not_verified_independent_animal_count": True, "owner_id": "not verified", "recording_session_dictionary": "not found in inspected README/tree"},
            "official repository accessible; 793 cropped WAV entries; three small original WAV probes downloaded and Git blob hashes verified",
            "accessible_audio_but_original_context_labels_unverified",
            ["No verified brushing/isolation/waiting-for-food row mapping; do not infer F/M filename tokens as food/context.",
             "Repository also contains looped copies for pretrained-model windows; those are not independent extra recordings.",
             "No full-data duplicate audit or model inference performed."],
            ["aster-droide_feline-age-prediction_repository.json", "aster-droide_feline-age-prediction_tree.json", "feline_age_README.md", "feline_age_license", "feline_age_audio_access_probes.json"],
            license="CC-BY-4.0 in repository README/license", repository_tree_sha=cat_tree["sha"],
            original_cropped_wav_entries=len(originals), original_cropped_audio_bytes=sum(r["size"] for r in originals)),
        candidate("meowsic", "Meowsic (Lund project)",
            ["https://meowsic.se/studies.html", "https://meowsic.se/resultsMeowing.html", "https://github.com/vdweijer/meowsic"],
            {"context_examples": ["feeding", "play", "door"], "complete_compatible_target_mapping": None},
            {"project_reports_about_70_cats": True, "public_per_recording_identity_table_verified": False},
            "official project pages HTTP 200; referenced GitHub API HTTP 404; no full licensed audio+annotation download verified",
            "data_access_and_target_mapping_unresolved",
            ["Results page explicitly describes most demonstrations as resynthesized versions of one cat; do not count these as independent natural recordings.",
             "Project recording scope is relevant, but it is not an accessible verified original-task test set."],
            ["meowsic_studies.html", "meowsic_examples.html", "public_access_log.json"], license="not verified for full recordings"),
        candidate("dogspeak", "DogSpeak", ["https://huggingface.co/datasets/ArlingtonCL2/DogSpeak_Dataset", "https://kenzhu2000.github.io/papers/acmmm25-dogspeak.pdf"],
            {"published_targets": ["breed", "sex", "dog_id"], "arousal": None, "valence": None},
            {"published_dogs": 156, "husky_and_shiba_included": True, "metadata_fields": ["filename", "breed", "sex", "dog_id"], "owner_or_source_video_id": "not in documented metadata columns"},
            "official dataset card HTTP 200; 77202 bark sequences reported; bulk audio not downloaded because compatible emotional labels absent",
            "identity_rich_but_emotion_labels_absent",
            ["DogSpeak IDs alone cannot establish disjointness from EmotionalCanines when the latter lacks the mapping.",
             "Card warns some dogs overlap CATVD; cannot count related collections as automatically independent."],
            ["dogspeak_readme.txt"], license="CC-BY-NC-SA-4.0"),
        candidate("shibascript", "ShibaScript", ["https://aclanthology.org/2023.findings-acl.869/", "https://github.com/XSiling/ShibaScript",
                "https://drive.google.com/drive/folders/12tOaO8pUXuPGXEymui6WFYB74c2lZwM4?usp=share_link"],
            {"targets": ["vocal phonetic transcription", "scenes", "activities"], "arousal": None, "valence": None},
            {"paper_reports_16_selected_uploader_dogs": True, "downloaded_identity_annotation_table": False},
            "official GitHub repository and data README HTTP 200; dataset points to Drive folder; web reader could not access that folder",
            "compatible_emotion_labels_absent_and_dataset_access_not_verified",
            ["The repository MIT license covers software wording; audio dataset license was not verified separately.",
             "Activity/scene labels cannot be converted into three-level emotion labels without new annotation."],
            ["shibascript_repository.json", "shibascript_tree.json", "shibascript_README.md", "shibascript_data_README.md", "shibascript_LICENSE"],
            license="MIT software; audio terms unresolved"),
        candidate("cremd", "CREMD: Crowd-Sourced Emotional Multimodal Dogs", ["https://arxiv.org/html/2602.15349v1"],
            {"categories": ["happy", "angry", "fearful", "neutral", "other"], "intensity": "1-5", "three_level_arousal_valence": False},
            {"paper_reports_dog_and_video_metadata": True, "downloaded_identity_mapping": False},
            "paper HTTP 200; v1 conclusion says release upon acceptance; no actual public downloadable release found in this bounded search",
            "future_release_not_usable_now",
            ["923 presentation clips are derived from 402 cleaned original videos; only 119 presentation clips include audio.",
             "Categorical emotion/intensity are not the original three-level arousal/valence schema."],
            ["cremd_article.html"], license="dataset license not verified"),
        candidate("mendeley_canine_2026", "A Real World Dataset of Canine Emotions Using Video and Audio", ["https://data.mendeley.com/datasets/5g5hg9hrkv/2"],
            {"categories": ["Happy", "Sad", "Angry", "Relaxed"], "label_origin_as_described": "unlabelled video recordings; emotion labels assigned through clustering algorithms"},
            {"description_reports_approximately_127_recordings": True, "dog_owner_session_ids_verified": False},
            "official public page HTTP 200; actual audio/file inventory not validated",
            "incompatible_labels_and_identity_unverified",
            ["Clustering-derived labels cannot be treated as independent human emotion ground truth.",
             "No permitted mapping to the original three-level labels was identified."],
            ["mendeley_dog_page.html"], license="CC-BY-NC-ND-4.0 reported on official page"),
        candidate("cat_sound_v2", "Cat Sound Classification Dataset V2 (Pandeya)", ["https://zenodo.org/records/4724180"],
            {"main_target": "ten sound/emotional-state classes", "original_three_context_schema": False},
            {"cat_owner_session_ids_verified": False},
            "official API HTTP 200 lists a 2514369-byte sample ZIP; full-data link is a Google Drive file whose content was not accessible through web reader",
            "different_label_schema_and_identity_unverified",
            ["Academic-research note preserved; no new original-context accuracy set established."],
            ["cat_sound_zenodo.json"], license="official academic-research-use note; audio-level license not independently verified"),
        candidate("assistance_dog_dimensional", "A Dimensional Approach to Canine Bark Analysis for Assistance Dog Signaling", ["https://zenodo.org/records/19165287"],
            {"training_source": "EmotionalCanines", "new_external_annotation_schema": "not released in this record"},
            {"external_dog_identity_mapping": False},
            "official API HTTP 200; only one 1197692-byte PDF listed, no audio dataset",
            "paper_only_existing_training_source",
            ["Qualitative external-validation claim in a paper does not supply an accessible labeled dataset."],
            ["assistance_dog_zenodo.json"]),
        candidate("dog_attachment_stress", "Rethinking dog stress behaviours: attachment framework", ["https://zenodo.org/records/17416858"],
            {"main_data": "behavioural/physiological study table"}, {"audio_identity_mapping": False},
            "official API HTTP 200; one Database.CSV of 30722 bytes; no audio file listed",
            "not_an_audio_release", ["A behavioural table cannot be used as acoustic test data."], ["stress_attachment_zenodo.json"]),
        candidate("catmeows_repackages", "CatMeows and derivative mirrors", ["https://zenodo.org/records/4008297", "https://huggingface.co/datasets/oliveirabruno01/openfarm-catmeows"],
            {"contexts": ["brushing", "waiting_for_food", "isolation_unfamiliar_environment"]},
            {"source_cat_owner_session_fields": True}, "existing source already used; derivative card identifies the same original release",
            "same_source_not_new_external_data", ["A new repository or split does not make old recordings or old animals independent new data."]),
        candidate("emotionalcanines_repackages", "EmotionalCanines / Barkopedia official release", ["https://github.com/tmdang1101/EmotionalCanines", "https://huggingface.co/datasets/ArlingtonCL2/BarkopediaDogEmotionClassification_Data"],
            {"arousal": ["Low", "Medium", "High"], "valence": ["Negative", "Neutral", "Positive"]},
            {"official_split_claim": "different dogs across sets", "per_clip_dog_owner_video_ids": "absent from inspected current release"},
            "existing source already used and author-release mapping previously audited",
            "same_source_not_new_external_data", ["A mirror supplies no additional independent animals or identity mapping."]),
    ]
    result = {"schema_version": "animal-voice-external-candidate-survey-v3", "created_at": datetime.now(timezone.utc).isoformat(),
        "scope": "new cat original three-context or dog original three-level arousal/valence audio with auditable identities; bounded official-source survey",
        "current_result": "no candidate yet passes target compatibility, actual access, and independent identity requirements together",
        "not_a_claim_that_no_such_dataset_exists": True, "new_external_accuracy_runs": 0,
        "candidate_count": len(candidates), "accepted_candidates": [], "candidates": candidates,
        "required_gate_before_any_future_evaluation": ["verify original per-clip labels and allowable target mapping before any inference",
            "verify animal/owner/session/source-video identifiers and group separation", "audit exact and transformed/cropped reuse against existing data",
            "freeze inclusion/exclusion and splits before seeing model outputs", "keep source labels separate from actual animal-state claims"],
        "author_contact_performed": False,
        "local_evidence_inventory": [artifact(p) for p in sorted(EVIDENCE.iterdir()) if p.is_file()]}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "candidate_survey.json").write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    human_overlap = sum(r["human_overlap_calls"] for r in audit["label_summary"] if r["tier"] == "calls")
    text = f"""外部数据 V3 候选调查（{result['created_at']}）

结论：本次核查的 {len(candidates)} 项来源中，尚无一项同时满足“与原任务标签兼容、音频实际可得、身份独立可审计”。这不是对全互联网不存在数据的断言。本轮未训练、未推理、未划分，也未联系作者。

实际取得的新录音
Dog Play Pant：https://zenodo.org/records/18972388
30 个完整 WAV、17 犬，总长 {audit['actual_duration_seconds']:.6f} 秒（约 124.70 分钟）。下载 ZIP 为 376,734,434 字节，官方 MD5 和全部 WAV 成员 CRC 已核验，原字节音频保存在 data/affect_external_v3/dog_play_pant/audio。
元数据犬编号与文件名、会话号逐一一致；没有主人编号或原视频编号。8 种犬种不含 Husky/Shiba，不能把 17 犬视为 17 独立主人。
第二层专家标注共 2,636 条：2,055 犬声音和 581 Human。犬声音与 Human 有正时长重叠的为 {human_overlap} 条；同一 calls 层的不同声型没有正时长重叠。逐条保留原字段、时间与重叠对象；仅去除标签首尾 Unicode 空白。区间端点相接不算重叠；任何 Human/noise 正时长交叉均标记。无 Human 标记不等于没有人声。
与旧 1,840 条原始清单比较，原生整段/标注裁片 exact 字节与 PCM 没有匹配，也未发现本批 exact 重复。由于采样率、裁剪、转码及原身份映射问题，这不能排除近重复或证明动物独立。
许可冲突保留：Zenodo API 为 CC-BY-4.0，作者 README 为 CC-BY-NC-4.0；本项目按非商业课程研究使用，不把冲突视为已解决。只有玩耍场景和声型标签，没有 arousal/valence；不把玩耍映射为积极情绪，也不另建声型分类任务。

最接近的其他候选
1. 猫年龄数据：https://github.com/aster-droide/feline-age-prediction 。公开清单确有 793 个原始裁片，已下载 3 个小音频验证 HTTP 200、长度与 Git blob 哈希。CC-BY-4.0。论文只说部分样本记录 food/attention/door/vet 语境，没有核实到原三情境的逐条标签表；不能把 F/M 文件名字符猜成情境。重复循环音频不能额外计数。
2. Meowsic：https://meowsic.se/studies.html 。有约 70 猫的自然互动研究，但未取得完整许可明确的音频和逐条标签；关联 GitHub 当前返回 404。结果页多数演示是同一只猫的重合成样例，不可充当新动物测试集。
3. DogSpeak：https://huggingface.co/datasets/ArlingtonCL2/DogSpeak_Dataset 。有 dog_id，且含 Husky/Shiba；公开标签是身份、犬种、性别，没有原三等级情绪。不能据此给现有情绪模型算准确率。
4. ShibaScript：https://github.com/XSiling/ShibaScript 。源码可得，数据 README 指向 Drive，文件访问未核实；场景、活动和声学转写不是三等级情绪标签，源码 MIT 也不自动解决音频许可。
5. CREMD：https://arxiv.org/html/2602.15349v1 。论文有犬/视频身份示例，但仍写接收后发布，未找到可用公开数据；923 个呈现版本源自 402 个视频，只有 119 个带音频版本，且标签体系不同。
6. 新 Mendeley 犬情绪来源：https://data.mendeley.com/datasets/5g5hg9hrkv/2 。约 127 视频，四类标签且说明由聚类分配；身份、实际文件与原三等级兼容性未核实，不能视为人工情绪真值。

其余来源和未通过原因见 candidate_survey.json。官方 HTTP 状态、访问时间、页面/API 快照和 SHA256 位于 data/affect_external_v3/source_evidence。完整犬数据审计见 dog_play_pant_audit.json，逐条会话/标注清单分别为 dog_play_pant_sessions.jsonl、dog_play_pant_annotations.jsonl。

后续采用条件：必须先核实原标签与身份，完成精确及重采样/裁剪近重复检查，再冻结纳入规则和分组；在此之前不报告“新动物情绪准确率”。
"""
    (OUT / "candidate_summary_zh.txt").write_text(text,encoding="utf-8")
    print(json.dumps({"status":"complete","candidates":len(candidates),"accepted":0,"model_runs":0}))


if __name__ == "__main__":
    main()
