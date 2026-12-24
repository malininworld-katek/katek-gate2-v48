"""Локальные тесты сервера. Выполните python test_serve.py рядом с serve.py."""
import contextlib
import http.client
import json
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch

import serve


class Imitator(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def send(self, value, status=200):
        body = value if isinstance(value, bytes) else serve.pack(value)
        self.send_response(status)
        if status == 302:
            self.send_header("Location", "/forbidden")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        with contextlib.suppress(BrokenPipeError, ConnectionResetError):
            self.wfile.write(body)

    def do_GET(self):
        self.server.calls.append(("GET", self.path, None))
        if self.path != "/api/tags":
            return self.send({}, 404)
        if self.server.delay:
            time.sleep(self.server.delay)
        self.send(self.server.tags, self.server.status)

    def do_POST(self):
        data = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.server.calls.append(("POST", self.path, data))
        self.send(self.server.answer, 200 if self.path == "/api/chat" else 404)


def start(server):
    threading.Thread(target=server.serve_forever, kwargs={"poll_interval": .025}, daemon=True).start()
    return server


class ServerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        page = Path(temp.name) / "models48.html"
        page.write_bytes(b"<!doctype html><title>Test</title>")
        cls.fake = start(ThreadingHTTPServer(("127.0.0.1", 0), Imitator))
        cls.app = start(serve.LocalServer(0, page))
        for server in (cls.fake, cls.app):
            cls.addClassCleanup(server.server_close)
            cls.addClassCleanup(server.shutdown)
        cls.host = f"127.0.0.1:{cls.app.server_port}"
        cls.origin = "http://" + cls.host
        local = patch.object(serve, "OLLAMA_PORT", cls.fake.server_port)
        local.start()
        cls.addClassCleanup(local.stop)

    def setUp(self):
        self.fake.tags = {"models": [{"name": "local:7b"}, {"name": "local:7b"},
                                    {"model": "project/model:small"},
                                    {"name": "hidden:cloud"}, {"name": "hidden:8b-cloud"},
                                    {"name": "remote:7b"}, {"name": "alias", "remote_model": "base"},
                                    {"name": "alias"}, {"name": "hidden", "details": {"remote_host": "node"}},
                                    {"name": "edge", "cloud": True}, {"name": "missing", "size": 0}]}
        self.fake.answer = {"message": {"role": "assistant", "content": "Проверьте единицы."}, "done": True}
        self.fake.calls, self.fake.status, self.fake.delay = [], 200, 0
        self.valid = {"model": "local:7b", "prompt": "Как проверить расчёт?"}

    def request(self, method="GET", path="/api/models", data=None, headers=None):
        h = {"Host": self.host}
        if method == "POST":
            h.update({"Origin": self.origin, "Content-Type": "application/json"})
        for key, value in (headers or {}).items():
            if value is None:
                h.pop(key, None)
            else:
                h[key] = value
        body = serve.pack(data) if data is not None and not isinstance(data, bytes) else data
        conn = http.client.HTTPConnection("127.0.0.1", self.app.server_port, timeout=4)
        try:
            conn.request(method, path, body=body, headers=h)
            with conn.getresponse() as r:
                raw = r.read()
                self.assertIsNone(r.getheader("Access-Control-Allow-Origin"))
                self.assertEqual(r.getheader("Cache-Control"), "no-store")
                if r.getheader("Content-Type", "").startswith("text/html"):
                    return r.status, raw
                obj = json.loads(raw)
                if r.status != 200:
                    self.assertTrue(obj.get("error"))
                return r.status, obj
        finally:
            conn.close()

    def ask(self, data=None, headers=None):
        return self.request("POST", "/api/ask", self.valid if data is None else data, headers)

    def test_only_page(self):
        for path in ["/", "/models48.html", "/models48.html?sp=71"]:
            self.assertEqual(self.request(path=path), (200, self.app.html))
        for path in ["/serve.py", "/another.html", "/api/chat", "/api/ask"]:
            self.assertEqual(self.request(path=path)[0], 404)
        self.assertEqual(self.fake.calls, [])

    def test_list(self):
        self.assertEqual(self.request(), (200, {"local": True, "models": ["local:7b", "project/model:small"]}))
        self.assertEqual(self.fake.calls, [("GET", "/api/tags", None)])

    def test_empty(self):
        self.fake.tags = {"models": []}
        self.assertEqual(self.request(), (200, {"models": [], "local": True}))

    def test_chat(self):
        self.assertEqual(self.ask(), (200, {"answer": "Проверьте единицы."}))
        self.assertEqual(len(self.fake.calls), 2)
        method, path, got = self.fake.calls[-1]
        self.assertEqual((method, path), ("POST", "/api/chat"))
        self.assertEqual(got, {"model": "local:7b", "stream": False, "messages": [
            {"role": "system", "content": serve.SYSTEM},
            {"role": "user", "content": self.valid["prompt"]}]})

    def test_limit(self):
        data = dict(self.valid, prompt="Я" * 3500)
        self.assertEqual(self.ask(data, {"Content-Type": "application/json; charset=utf-8"})[0], 200)
        self.assertEqual(self.ask(dict(data, prompt="Я" * 3501))[0], 400)
        self.assertEqual(self.ask(b" " * (serve.MAX_POST + 1))[0], 413)

    def test_malformed(self):
        for obj in [b"null", [], {}, {"model": "local:7b"},
                    dict(self.valid, extra=True), dict(self.valid, prompt=1),
                    dict(self.valid, model=[]), dict(self.valid, prompt="   "),
                    b'{', b'\xff', b'{"model":"a","model":"b","prompt":"x"}']:
            with self.subTest(obj=obj):
                self.assertEqual(self.ask(obj)[0], 400)
        self.assertEqual(self.ask(headers={"Content-Type": "text/plain"})[0], 415)
        self.assertEqual(self.fake.calls, [])

    def test_origin(self):
        for header in [{"Host": "localhost"}, {"Origin": "null"}, {"Origin": None},
                       {"Origin": self.origin + "/"}, {"Origin": "http://127.0.0.1:11434"}]:
            self.assertEqual(self.ask(headers=header)[0], 403)
        self.assertEqual(self.request("OPTIONS", "/api/ask")[0], 405)
        self.assertEqual(self.fake.calls, [])

    def test_fresh_list(self):
        self.request()
        self.fake.tags["models"] = self.fake.tags["models"][2:]
        for name in ["local:7b", "other", "hidden:cloud", "alias", "remote:7b"]:
            self.assertEqual(self.ask(dict(self.valid, model=name))[0], 400)
        self.assertFalse(any(c[0] == "POST" for c in self.fake.calls))

    def test_no_redirect(self):
        self.fake.status = 302
        code, data = self.request()
        self.assertEqual(code, 502)
        self.assertTrue(data["local"])
        self.assertEqual(data["models"], [])
        self.assertEqual(len(self.fake.calls), 1)

    def test_bad_upstream(self):
        for chunk in [b"{", {}, {"models": None}, b"x" * (serve.MAX_UPSTREAM + 1)]:
            self.fake.tags = chunk
            code, data = self.request()
            self.assertEqual((code, data["local"], data["models"]), (502, True, []))

    def test_empty_or_tool_response(self):
        for msg in [{}, {"content": ""}, {"content": "x", "tool_calls": [{"name": "ignored"}]}]:
            self.fake.answer = {"message": msg}
            self.assertEqual(self.ask()[0], 502)

    def test_timeout(self):
        self.fake.delay = .15
        with patch.object(serve, "TAGS_TIMEOUT", .04):
            code, data = self.request()
        self.assertEqual(code, 504)
        self.assertTrue(data["local"])

    def test_busy(self):
        with self.app.slot:
            self.assertEqual(self.ask()[0], 429)
        self.assertEqual(self.fake.calls, [])

    def test_offline(self):
        with ThreadingHTTPServer(("127.0.0.1", 0), Imitator, bind_and_activate=False) as quiet:
            quiet.server_bind()
            with patch.object(serve, "OLLAMA_PORT", quiet.server_port):
                code, data = self.request()
                self.assertEqual(code, 503)
                self.assertTrue(data["local"])
                self.assertEqual(data["models"], [])


if __name__ == "__main__":
    unittest.main(verbosity=2)
