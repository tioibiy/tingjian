"""Synthetic inputs only. All files live in disposable temporary directories."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from uuid import uuid4

if __package__:
    from . import feedback
else:
    import feedback


def fixture(**changes):
    row = dict(schema="tingjian-feedback-v1", id=str(uuid4()), version="2026.12.17",
               createdAt="2026-12-17T02:22:00.010Z", role="study", task="label",
               outcome="done", comment="仅供自动化测试", consent=True)
    row.update(changes)
    return row


def encoded(row):
    return json.dumps(row, ensure_ascii=False).encode("utf-8")


class FeedbackTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)

    def write(self, name, row):
        (self.folder / name).write_bytes(encoded(row))

    def test_validation(self):
        row = fixture(comment="声" * 500)
        self.assertEqual(feedback.validate(encoded(row)), row)
        for key in row:
            with self.subTest(missing=key), self.assertRaises(ValueError):
                feedback.validate(encoded({k: v for k, v in row.items() if k != key}))
        for changes in [
            {"consent": False}, {"consent": 1}, {"role": {}}, {"role": "staff"},
            {"email": "private"}, {"createdAt": "2026-12-17T17:00:00+08:00"},
            {"createdAt": "2026-02-30T15:00:00Z"}, {"outcome": "partial"},
            {"comment": " \n\t "}, {"comment": "声" * 501}, {"comment": "a\x00b"},
            {"comment": "a\u202eb"}, {"comment": "\u200d"}, {"id": "bad"},
            {"id": str(uuid4()).replace("-", "")}, {"id": "0" * 32}, {"task": "none"},
            {"schema": "other"}, {"version": "2026.12.16"}
        ]:
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                feedback.validate(encoded(fixture(**changes)))
        for raw in [b'{"id":1,"id":2}', b"[]", b"{", b"\xff", b"x" * 16385,
                    encoded(row).replace(b'{"schema"', b'{"consent":false, "schema"')]:
            with self.assertRaises(ValueError):
                feedback.validate(raw)

    def test_grouping_and_privacy(self):
        records = [fixture(task=t, outcome=o) for t in feedback.TASKS for o in feedback.OUTCOMES]
        for n, row in enumerate(records):
            self.write(f"private-{n}.JSON", row)
        self.write("repeat.json", dict(records[0], id=records[0]["id"].upper()))
        self.write("not-json.txt", fixture())
        (self.folder / "deeper").mkdir()
        self.write("deeper/x.json", fixture())
        batch = feedback.collect(self.folder)
        self.assertEqual(len(batch[0]), 15)
        self.assertEqual(batch[1:], ([], set(), 1))
        text = feedback.render(batch)
        for task in feedback.TASKS.values():
            self.assertIn(f"| {task} | 1 | 1 | 1 | 3 |", text)
        self.assertIn("| 合计 | 5 | 5 | 5 | 15 |", text)
        for row in records:
            self.assertEqual(text.count(row["id"]), 1)
        for raw in ["private", records[0]["createdAt"], records[0]["comment"]]:
            self.assertNotIn(raw, text)

    def test_conflicts_and_malformed(self):
        a = fixture()
        self.write("a.json", a)
        self.write("b.json", dict(a, comment="冲突数据"))
        self.write("c.json", a)
        (self.folder / "d.json").write_text("{", encoding="utf-8")
        self.write("e.json", fixture(consent=False))
        self.assertEqual(feedback.collect(self.folder), ({}, [4, 5], {a["id"]}, 0))

    def test_indented_code(self):
        payload = "测试\n```\r\n<img src=x>\u2028# 标题\t[打开](https://example.com)|"
        self.write("in.json", fixture(comment=payload))
        msg = feedback.render(feedback.collect(self.folder), comments=True)
        lines = [line for line in msg.splitlines() if any(t in line for t in ["<img", "# 标题", "```", "[打开]"])]
        self.assertEqual(lines, ["    " + " ".join(payload.split())])

    def test_cli_zero_valid_and_overwrite_protection(self):
        out = self.folder / "summary.md"
        args = [str(self.folder), "-o", str(out)]
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(feedback.main(args), 1)
            original = out.read_bytes()
            self.write("one.json", fixture())
            with self.assertRaises(SystemExit):
                feedback.main(args)
            self.assertEqual(out.read_bytes(), original)
            args[-1] = str(self.folder / "private.md")
            self.assertEqual(feedback.main(args + ["--comments"]), 0)
            self.assertIn("仅供自动化测试", Path(args[-1]).read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
