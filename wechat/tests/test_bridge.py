"""HTTP contract used by the native client, with no dependence on developer credentials."""
import http.client
import io
import json
from pathlib import Path
import sys
import threading
import unittest
from unittest.mock import patch

import soundfile as sf

APP_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(APP_DIR))
import server


class BridgeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.httpd = server.Bridge(port=0)
        cls.worker = threading.Thread(target=cls.httpd.serve_forever, daemon=True)
        cls.worker.start()

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()
        cls.worker.join(timeout=2)

    def call(self, path, data=None, headers=None, expected=200):
        conn = http.client.HTTPConnection("127.0.0.1", self.httpd.server_port, timeout=12)
        conn.request("GET" if data is None else "POST", path, data, headers={
            "X-Tingjian-Client": server.APP, "Content-Type": "application/json", **(headers or {})})
        r = conn.getresponse()
        resp = r.read()
        conn.close()
        self.assertEqual(r.status, expected, resp[:300])
        return json.loads(resp) if "json" in r.headers["Content-Type"] else resp

    def test_access(self):
        self.assertIn("听见服务已连通", self.call("/", headers={"X-Tingjian-Client":""}).decode())
        self.call("/", headers={"Host":"other.invalid"}, expected=403)
        self.call("/", b"{}", headers={"X-Tingjian-Client":""}, expected=403)
        self.assertEqual(self.call("/api/health")["app"], server.APP)
        self.call("/api/health", headers={"X-Tingjian-Client":""}, expected=403)
        self.call("/api/health", headers={"Host":"other.invalid"}, expected=403)
        self.call("/api/../app.json", expected=404)
        self.call("/api/identify", b'{"source":"/review/codec/0.wav"}', expected=400)
        self.call("/api/identify", b'{"source":"http://other.invalid/audio"}', expected=400)
        self.call("/api/identify", b'[]', expected=400)
        self.call("/api/identify", b'bad', {"Content-Type": "multipart/form-data"}, 400)

    def test_media(self):
        for source in ("/identify/example/bird", "/review/rare/0.wav", "/review/codec/1.wav"):
            audio = self.call("/api" + source + "?play=1")
            self.assertEqual(sf.info(io.BytesIO(audio)).subtype, "PCM_16")
        self.assertEqual(self.call("/api/identify/example/bird")[:4], b"fLaC")

    def test_upload(self):
        data = (APP_DIR / "miniprogram/demo/cat.wav").read_bytes()
        frames = [
            b'Content-Disposition: form-data; name="animal"\r\n\r\ncat',
            'Content-Disposition: form-data; name="filename"\r\n\r\n声音.wav'.encode(),
            b'Content-Disposition: form-data; name="file"; filename="tmp.wav"\r\nContent-Type: audio/wav\r\n\r\n' + data
        ]
        raw = b"--test123\r\n" + b"\r\n--test123\r\n".join(frames) + b"\r\n--test123--\r\n"
        with patch("backend.identify.handle", return_value={"ok": True}) as handler:
            self.call("/api/identify", raw, {"Content-Type":'multipart/form-data; boundary="test123"'})
            args = handler.call_args.args
            self.assertEqual(args[3], {"animal":"cat", "filename":"声音.wav"})
            self.assertEqual(args[4], ("tmp.wav", data))

    def test_reference_audio(self):
        data = (APP_DIR / "miniprogram/demo/bird.wav").read_bytes()
        url = "/china/" + "0" * 32 + "/clip.wav?start=1.1"
        with patch("backend.china.handle", return_value=("audio/wav",data,"clip.wav")) as source:
            with patch("backend.identify.handle", return_value={"ok":True}) as target:
                self.call("/api/identify", json.dumps({"animal":"bird","source":url}))
                self.assertEqual(source.call_args.args[2], {"start":"1.1"})
                self.assertEqual(target.call_args.args[4], ("clip.wav",data))


if __name__ == "__main__":
    unittest.main()
