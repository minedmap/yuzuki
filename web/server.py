"""유즈키 테스트 채팅 웹 (CPU). 상태는 클라이언트가 전체 대화를 보냄.
실행: PYTHONPATH=src .venv/bin/python web/server.py <model_dir> [port]
"""
import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from yuzuki.infer.chat import Generator  # noqa: E402
from yuzuki.template import render, set_format  # noqa: E402
import os
set_format(os.environ.get("YUZUKI_FORMAT", "chatml"))
from yuzuki.tags import escape_text  # noqa: E402

MODEL = sys.argv[1]
PORT = int(sys.argv[2]) if len(sys.argv) > 2 else 8770
HTML = (Path(__file__).parent / "index.html").read_bytes()
LLAMA = MODEL.startswith("http")  # llama-server URL이면 그쪽으로 생성
if LLAMA:
    import urllib.request
    MAX_NEW = {"short": 64, "medium": 160, "long": 400}

    class _G:
        length = "short"
        gen_kw = {"temperature": 0.8}

        def _body(self, prompt, stream=False):
            return json.dumps({"prompt": prompt, "stream": stream, "n_predict": MAX_NEW[self.length], "temperature": self.gen_kw["temperature"],
                               "top_p": 0.9, "repeat_penalty": 1.08, "cache_prompt": True,
                               "stop": ["<|im_end|>", "<|endoftext|>", "<tool_call>", "</tool_call>", "<|im_start|>", "<|eot_id|>", "<|start_header_id|>"]}).encode()

        def stream(self, prompt):
            r = urllib.request.urlopen(urllib.request.Request(MODEL + "/completion", self._body(prompt, True), {"Content-Type": "application/json"}), timeout=300)
            for line in r:
                line = line.decode("utf-8", "ignore").strip()
                if line.startswith("data: "):
                    d = json.loads(line[6:])
                    if d.get("content"):
                        yield d["content"]
                    if d.get("stop"):
                        break

        def __call__(self, prompt):
            body = json.dumps({"prompt": prompt, "n_predict": MAX_NEW[self.length], "temperature": self.gen_kw["temperature"],
                               "top_p": 0.9, "repeat_penalty": 1.08, "cache_prompt": True,
                               "stop": ["<|im_end|>", "<|endoftext|>", "<tool_call>", "</tool_call>", "<|im_start|>", "<|eot_id|>", "<|start_header_id|>"]}).encode()
            r = urllib.request.urlopen(urllib.request.Request(MODEL + "/completion", body, {"Content-Type": "application/json"}), timeout=300)
            return json.loads(r.read())["content"].strip()
    g = _G()
else:
    g = Generator(MODEL)
lock = threading.Lock()


class H(BaseHTTPRequestHandler):
    def _send(self, code, body, ctype="application/json; charset=utf-8"):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path.rstrip("/") in ("", "/index.html"):
            return self._send(200, HTML, "text/html; charset=utf-8")
        if self.path == "/health":
            return self._send(200, json.dumps({"ok": True, "model": MODEL}).encode())
        self._send(404, b"{}")

    def do_POST(self):
        if self.path not in ("/chat", "/chat_stream"):
            return self._send(404, b"{}")
        try:
            req = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
            hist = req["messages"][-16:]  # user/assistant 교대, 마지막은 user
            tags = {"database": [escape_text(d) for d in req.get("database", []) if d.strip()][:8],
                    "scene": req.get("scene", "mood=기본 intensity=0 stage=처음"),
                    "judge": req.get("judge", "mode=일상 length=short")}
            msgs = []
            for m in hist:
                mm = {"role": m["role"], "content": escape_text(m["content"])}
                if m["role"] == "user":
                    mm["tags"] = tags
                msgs.append(mm)
            prompt = render(msgs, add_generation_prompt=True).text
            length = tags["judge"].split("length=")[-1].split()[0] if "length=" in tags["judge"] else "short"
            if self.path == "/chat_stream" and LLAMA:
                return self._stream(prompt, length, req)
            with lock:
                g.length = length if length in ("short", "medium", "long") else "short"
                g.gen_kw["temperature"] = float(req.get("temperature", 0.8))
                reply = g(prompt)
            self._send(200, json.dumps({"reply": reply}, ensure_ascii=False).encode())
        except Exception as e:  # noqa: BLE001
            self._send(500, json.dumps({"error": str(e)}, ensure_ascii=False).encode())

    def _stream(self, prompt, length, req):
        self.send_response(200)
        self.send_header("Content-Type", "application/x-ndjson; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Accel-Buffering", "no")
        self.end_headers()
        with lock:
            g.length = length if length in ("short", "medium", "long") else "short"
            g.gen_kw["temperature"] = float(req.get("temperature", 0.8))
            try:
                for piece in g.stream(prompt):
                    self.wfile.write((json.dumps({"t": piece}, ensure_ascii=False) + "\n").encode())
                    self.wfile.flush()
            except Exception as e:  # noqa: BLE001
                self.wfile.write((json.dumps({"error": str(e)}, ensure_ascii=False) + "\n").encode())
        self.close_connection = True

    def log_message(self, *a):
        pass


print(f"serving {MODEL} on :{PORT}", flush=True)
ThreadingHTTPServer(("127.0.0.1", PORT), H).serve_forever()
