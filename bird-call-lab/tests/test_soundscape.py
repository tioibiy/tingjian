from __future__ import annotations

import hashlib
import io
import csv
import json
from types import SimpleNamespace
from pathlib import Path
import sys
import tempfile
import tarfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "src"))
from prepare_ceb_soundscape import (explicit_type, interval, materialize, project_split,
                                    safe_relative, select_candidates, window_labels,
                                    project_identity, source_identity, extract_selected,
                                    main as prepare_main)
from download_ceb_soundscape import download
from download_ceb_soundscape import main as download_main


def row(species="Parus major", kind="song", start=0, end=5, project=1, file=1):
    return {"dataset_name": "train_soundscape", "scientific_name": species,
            "ebird#voc_type": "gretit#" + kind, "start_time": str(start), "end_time": str(end),
            "filepath": f"TR{project:03d}/{file:06d}.flac",
            "license": "CC-BY 4.0", "label_status": "valid"}


class SoundscapeTests(unittest.TestCase):
    def test_real_and_documented_paths_share_identity(self):
        actual = "TR001/000001.flac"
        documented = "train_soundscape_project_001/audio_000001.flac"
        self.assertEqual(str(safe_relative(actual)), actual)
        self.assertEqual(str(safe_relative(documented)), documented)
        self.assertEqual(source_identity(actual), source_identity(documented))
        self.assertEqual(project_identity("train_soundscape_project_001"), "TR001")
        self.assertEqual(project_split("TR001"), project_split("train_soundscape_project_001"))
        one = row()
        two = dict(row(start=6, end=10), filepath=documented)
        selected, _, _ = select_candidates([one, two], {"Parus major"})
        self.assertEqual({r["source_relative_path"] for r in selected}, {actual, documented})
        self.assertEqual({r["source_group"] for r in selected}, {"TR001"})
        self.assertEqual(len({r["parent_id"] for r in selected}), 1)

    def test_aliases_are_included_in_overlap_screening(self):
        one = row()
        two = dict(row(species="Anas platyrhynchos", start=2, end=7),
                   filepath="train_soundscape_project_001/audio_000001.flac")
        selected, multi, _ = select_candidates([one, two], {"Parus major"})
        self.assertEqual(selected, [])
        self.assertEqual(len(multi), 2)

    def test_missing_and_conflicting_types_stay_unsupervised(self):
        for kind in ("", "something", "unknown"):
            self.assertIsNone(explicit_type(row(kind=kind)))
        one, two = row(), row(kind="alarm call", start=2, end=7)
        self.assertEqual(window_labels(one, [one, two])[1], [])

    def test_overlap_includes_out_of_scope_and_multilabel_rows(self):
        one, two = row(), row(species="Anas platyrhynchos", start=2, end=7)
        selected, multi, survey = select_candidates([one, two], {"Parus major"})
        self.assertEqual(selected, [])
        self.assertEqual(len(multi), 2)
        one = row(species="Parus major|Cyanistes caeruleus")
        self.assertEqual(select_candidates([one], {"Parus major"})[0], [])

    def test_same_species_overlaps_keep_species_but_mask_type(self):
        selected, _, _ = select_candidates([row(), row(kind="alarm call", start=2, end=7)], {"Parus major"})
        self.assertEqual(len(selected), 2)
        self.assertTrue(all(r["types"] == [] for r in selected))
        self.assertTrue(all(r["annotated_types"] == [] for r in selected))

    def test_even_known_weak_type_requires_review(self):
        selected, _, _ = select_candidates([row(kind="alarm call")], {"Parus major"})
        self.assertEqual(selected[0]["annotated_types"], ["alarm call"])
        self.assertEqual(selected[0]["types"], [])

    def test_project_roles_are_stable_and_parent_bound(self):
        rows = [row(project=4, file=i) for i in range(1, 4)]
        selected, _, _ = select_candidates(rows, {"Parus major"})
        self.assertEqual(len({r["split"] for r in selected}), 1)
        first = {r["source_relative_path"]: r["split"] for r in selected}
        selected2, _, _ = select_candidates(list(reversed(rows)), {"Parus major"})
        self.assertEqual(first, {r["source_relative_path"]: r["split"] for r in selected2})

    def test_invalid_paths_and_times_are_rejected(self):
        for path in ("../x.flac", "C:/x.flac", "/tmp/x.flac", "test_soundscape_project_001/x.flac",
                     "TR001/../000001.flac", "TR001\\000001.flac", "TR001/./000001.flac",
                     "TR001//000001.flac", "TR001/000001.flac:stream", "TR001/random.flac"):
            with self.assertRaises(ValueError):
                safe_relative(path)
        self.assertIsNone(interval(row(start=float("nan"))))
        self.assertIsNone(interval(row(start=4, end=4)))
        self.assertEqual(interval(row(start=-1, end=4)), (0, 4.0))

    def test_real_audio_crop_clips_edge_and_checks_frozen_identity(self):
        import numpy as np
        import soundfile as sf
        from birdcall.data import sha256_file
        with tempfile.TemporaryDirectory(dir=ROOT / ".test_tmp") as directory:
            base = Path(directory)
            metadata = row(start=0, end=5)
            source = base / "audio" / metadata["filepath"]
            source.parent.mkdir(parents=True)
            sf.write(source, .1 * np.sin(np.arange(64000) * .1), 16000, subtype="PCM_16")
            selected, _, _ = select_candidates([metadata], {"Parus major"})
            records, rejected = materialize(selected, base / "audio", base / "out", [], archive_verified=True)
            self.assertEqual(len(records), 1)
            self.assertEqual(records[0]["duration_seconds"], 4)
            self.assertEqual(records[0]["types"], [])
            records, rejected = materialize(selected, base / "audio", base / "blocked",
                                              [{"parent_sha256": sha256_file(source)}], archive_verified=True)
            self.assertEqual(records, [])
            self.assertEqual(rejected["frozen_data_parent_overlap"], 1)

    def test_same_pcm_cross_project_splits_are_removed(self):
        import numpy as np
        import soundfile as sf
        projects = {}
        for project in range(1, 100):
            split = project_split(f"train_soundscape_project_{project:03d}")
            projects.setdefault(split, project)
        with tempfile.TemporaryDirectory(dir=ROOT / ".test_tmp") as directory:
            base = Path(directory)
            metadata = [row(project=projects[s]) for s in ("train", "test")]
            for r in metadata:
                source = base / "audio" / r["filepath"]
                source.parent.mkdir(parents=True)
                sf.write(source, .1 * np.sin(np.arange(80000) * .1), 16000, subtype="PCM_16")
            selected, _, _ = select_candidates(metadata, {"Parus major"})
            records, rejected = materialize(selected, base / "audio", base / "out", [], archive_verified=True)
            self.assertEqual(records, [])
            self.assertEqual(rejected["cross_split_identity_component"], 2)

    def test_failed_download_does_not_publish_and_resume_is_strict(self):
        class Response(io.BytesIO):
            status = 200
            headers = {"Content-Length": "3"}
        with tempfile.TemporaryDirectory(dir=ROOT / ".test_tmp") as directory:
            with patch("download_ceb_soundscape.FILES", {"train_soundscape.csv": hashlib.md5(b"abc").hexdigest()}):
                result = download("train_soundscape.csv", directory, opener=lambda *a, **k: Response(b"abc"))
                self.assertTrue(result["verified"])
            target = Path(directory) / "train_soundscape.csv"
            target.unlink()
            part = target.with_name(target.name + ".part")
            part.write_bytes(b"a")
            with self.assertRaises(ValueError):
                download("train_soundscape.csv", directory, opener=lambda *a, **k: Response(b"abc"))
            self.assertEqual(part.read_bytes(), b"a")
            self.assertFalse(target.exists())

    def test_low_space_reports_sizes_and_leaves_no_partial(self):
        class Response(io.BytesIO):
            status = 200
            headers = {"Content-Length": "1000000"}
        with tempfile.TemporaryDirectory(dir=ROOT / ".test_tmp") as directory:
            with patch("download_ceb_soundscape.shutil.disk_usage", return_value=SimpleNamespace(free=1024)):
                with self.assertRaisesRegex(OSError, "available=.*required=.*--audio-output"):
                    download("train_soundscape.tar.gz", directory, opener=lambda *a, **k: Response(b""))
            self.assertEqual([p.name for p in Path(directory).iterdir()], ["train_soundscape.tar.gz.download.lock"])

    def test_cli_keeps_metadata_and_audio_in_separate_directories(self):
        with tempfile.TemporaryDirectory(dir=ROOT / ".test_tmp") as directory:
            metadata, audio = Path(directory) / "metadata", Path(directory) / "external-audio"
            argv = ["download_ceb_soundscape.py", "--audio", "--output", str(metadata), "--audio-output", str(audio)]
            with patch.object(sys, "argv", argv), patch("download_ceb_soundscape.download", return_value={}) as mocked:
                self.assertEqual(download_main(), 0)
            self.assertEqual(mocked.call_args_list[0].args, ("train_soundscape.csv", metadata))
            self.assertEqual(mocked.call_args_list[1].args, ("train_soundscape.tar.gz", audio))

    def test_external_archive_extracts_real_tr_paths_and_crops(self):
        import numpy as np
        import soundfile as sf
        with tempfile.TemporaryDirectory(dir=ROOT / ".test_tmp") as directory:
            base = Path(directory)
            external = base / "external" / "train_soundscape.tar.gz"
            external.parent.mkdir()
            source = io.BytesIO()
            sf.write(source, .1 * np.sin(np.arange(16000) * .1), 16000, format="FLAC", subtype="PCM_16")
            raw = source.getvalue()
            with tarfile.open(external, "w:gz") as bundle:
                member = tarfile.TarInfo("./TR001/000001.flac")
                member.size = len(raw)
                bundle.addfile(member, io.BytesIO(raw))
            output = base / "project" / "prepared"
            with patch("prepare_ceb_soundscape.FILES", {"train_soundscape.tar.gz": hashlib.md5(external.read_bytes()).hexdigest()}):
                evidence = extract_selected(external, output / "audio", {"TR001/000001.flac"})
            selected, _, _ = select_candidates([row(end=1)], {"Parus major"})
            records, rejected = materialize(selected, output / "audio", output, [], archive_verified=True)
            self.assertEqual(evidence["extracted_files"], 1)
            self.assertEqual(evidence["extracted_bytes"], len(raw))
            self.assertEqual(len(records), 1)
            self.assertEqual(records[0]["duration_seconds"], 1)

    def test_unready_archive_leaves_output_uncreated(self):
        with tempfile.TemporaryDirectory(dir=ROOT / ".test_tmp") as directory:
            base = Path(directory)
            report = base / "runs/ceb_full_birdnet_v2/report.json"
            report.parent.mkdir(parents=True)
            report.write_text(json.dumps({"training_support": {"species": {"Parus major": {"supported": True}}}}), encoding="utf-8")
            metadata = base / "metadata.csv"
            with metadata.open("w", encoding="utf-8", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(row()))
                writer.writeheader(); writer.writerow(row())
            expected = {"train_soundscape.csv": hashlib.md5(metadata.read_bytes()).hexdigest(),
                        "train_soundscape.tar.gz": "0" * 32}
            archive = base / "archive.tar.gz"
            for bad_archive in (False, True):
                output = base / ("invalid" if bad_archive else "missing")
                if bad_archive:
                    archive.write_bytes(b"damaged archive")
                argv = ["prepare_ceb_soundscape.py", "--metadata", str(metadata), "--archive", str(archive), "--output", str(output)]
                with patch.object(sys, "argv", argv), patch("prepare_ceb_soundscape.ROOT", base), patch("prepare_ceb_soundscape.FILES", expected):
                    with self.assertRaises((FileNotFoundError, ValueError)):
                        prepare_main()
                self.assertFalse(output.exists())

    @unittest.skipUnless((ROOT / "data/ceb/train_soundscape.csv").is_file(), "Official metadata has not been downloaded")
    def test_downloaded_official_metadata_end_to_end(self):
        metadata = ROOT / "data/ceb/train_soundscape.csv"
        self.assertEqual(hashlib.md5(metadata.read_bytes()).hexdigest(), "55b5e3f99566c5bb3ba4fb5b833424da")
        with metadata.open(encoding="utf-8-sig", newline="") as f:
            rows = list(csv.DictReader(f))
        report = json.loads((ROOT / "runs/ceb_full_birdnet_v2/report.json").read_text(encoding="utf-8"))
        supported = {s for s, info in report["training_support"]["species"].items() if info["supported"]}
        selected, multi, survey = select_candidates(rows, supported)
        self.assertEqual(len(rows), 62298)
        self.assertEqual(survey["selected_windows"], 2820)
        self.assertEqual(survey["selected_parent_recordings"], 1356)
        self.assertEqual(set(survey["selected_species"]), supported)
        self.assertTrue(all(r["types"] == [] and r["source_relative_path"].startswith("TR") for r in selected))


if __name__ == "__main__":
    unittest.main()
