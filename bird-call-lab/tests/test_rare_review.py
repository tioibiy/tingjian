from __future__ import annotations

import json
from pathlib import Path
import shutil
import subprocess
import sys
import unittest

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from build_rare_review import inspect, select, sha256_file, load_records


def row(name, parent, start, species="bird"):
    return dict(id=name, parent_pcm_sha256=parent, pcm_sha256=name, hint="alarm call",
                species=species, start_seconds=start, end_seconds=start+5)


class ReviewTests(unittest.TestCase):
    def test_holdout_and_unmasked_types_rejected(self):
        candidate = dict(split="train", annotation_quality="weak", types=[],
                         species="bird", species_labels=["bird"], annotated_types=[])
        for invalid in [dict(split="test"), dict(split="validation"), dict(types=["alarm call"]),
                        dict(species_labels=["bird", "other"]), dict(annotation_quality="strong")]:
            with self.assertRaises(ValueError):
                inspect({**candidate, **invalid}, "weak", ROOT)
        self.assertIsNone(inspect(candidate, "weak", ROOT))

    def test_overlap_duplicates_and_order(self):
        data = [row("a", "one", 0), row("b", "one", 3), row("c", "one", 5),
                row("d", "two", 2), row("e", "three", 9, "other"),
                dict(row("f", "four", 8), pcm_sha256="d")]
        queue, dropped = select(data)
        self.assertEqual(select(reversed(data)), (queue, dropped))
        self.assertEqual([q["id"] for q in queue], ["a", "e", "d", "c"])
        self.assertEqual([q["first_parent"] for q in queue], [True, True, True, False])
        self.assertEqual([d["reason"] for d in dropped], ["parent_overlap", "same_pcm"])
        with self.assertRaises(ValueError):
            select(data + [dict(row("h", "five", 19, "other"), pcm_sha256="a")])

    @unittest.skipUnless(shutil.which("node"), "Node.js required to exercise the export")
    def test_export_excludes_pending_and_rejects_invalid_bounds(self):
        template = (ROOT / "tools/rare_review.html").read_text(encoding="utf8").split("<script>")[1].split("</script>")[0]
        data = {"queue": [dict(id="one", start_seconds=410, duration=5, sha256="pinned"), {"id": "two"}],
                "audit": {"inputs": {"weak": "abc"}, "queue_sha256": "frozen"}}
        script = template.replace("/*DATA*/", json.dumps(data))
        subprocess.run(["node", "--check"], input=script, text=True, check=True)
        helper = script.split("const $=")[0] + """
const assert=require('node:assert/strict'),x=queue[0];
for(const pair of [[0,6],[4,4],[-1,4],[NaN,4],[1,Infinity]])assert.throws(()=>review(x,"match",...pair,""));
assert.throws(()=>review(x,"",0,5,""));
const out=payload({one:review(x,"match",.12,2.03,"abc")});
assert.equal(out.reviews.length,1);
const r=out.reviews[0];
assert.equal(r.parent_begin,410.12);assert.equal(r.parent_end,412.03);assert.equal(r.sha256,"pinned");
assert.equal(r.types,undefined);assert.equal(out.queue_sha256,"frozen");
assert.equal(out.usage,"review_only");
"""
        subprocess.run(["node"], input=helper, text=True, check=True)


REPORT = ROOT / "reports/rare_review_v1"


@unittest.skipUnless((REPORT / "audit.json").is_file(), "Build the local rare review queue first")
class GeneratedReportTests(unittest.TestCase):
    def test_frozen_queue_and_audio(self):
        audit = json.loads((REPORT / "audit.json").read_text(encoding="utf8"))
        self.assertEqual(sha256_file(REPORT / "candidates.jsonl"), audit["queue_sha256"])
        self.assertEqual(sha256_file(REPORT / "references.jsonl"), audit["references_sha256"])
        queue = load_records(REPORT / "candidates.jsonl")
        self.assertEqual(len(queue), 132)
        self.assertEqual(len({r["parent_pcm_sha256"] for r in queue[:38]}), 38)
        self.assertEqual(len({r["pcm_sha256"] for r in queue}), 132)
        by_parent = {}
        for r in queue:
            self.assertNotIn("types", r)
            self.assertEqual((r["split"], r["annotation_quality"]), ("train", "weak"))
            path = REPORT / r["preview"]
            self.assertEqual(sha256_file(path), r["preview_sha256"])
            signal, rate = sf.read(path)
            self.assertEqual((len(signal), rate), (round(r["duration"]*rate), r["sample_rate"]))
            self.assertTrue(0 < np.max(np.abs(signal)) < .795)
            by_parent.setdefault(r["parent_pcm_sha256"], []).append((r["start_seconds"], r["end_seconds"]))
        for intervals in by_parent.values():
            intervals.sort()
            self.assertTrue(all(a[1] <= b[0] for a, b in zip(intervals, intervals[1:])))
        refs = load_records(REPORT / "references.jsonl")
        self.assertEqual(len(refs), 4)
        self.assertTrue(all(r["annotation_quality"] == "strong" for r in refs))

    @unittest.skipUnless((ROOT / "data/ceb_soundscape_v1/soundscape_train.jsonl").is_file(), "Local source data required")
    def test_source_binding(self):
        audit = json.loads((REPORT / "audit.json").read_text(encoding="utf8"))
        for info in audit["inputs"].values():
            self.assertEqual(sha256_file(ROOT / info["file"]), info["sha256"])
        for r in load_records(REPORT / "references.jsonl"):
            self.assertEqual(sha256_file(REPORT / r["preview"]), r["sha256"])
        for r in load_records(REPORT / "candidates.jsonl"):
            self.assertEqual(sha256_file(ROOT / r["file"]), r["sha256"])


if __name__ == "__main__":
    unittest.main()

