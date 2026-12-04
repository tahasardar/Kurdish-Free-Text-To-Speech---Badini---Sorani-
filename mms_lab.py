"""Loopback-only preview for comparing the Northern Kurdish MMS voices."""

from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import threading

from .mms_loudness import normalize_loudness
from .mms_variants import create_mms_voices


PAGE = Path(__file__).with_name("mms_lab.html")
MODEL_DIR = Path.home() / "Library/Application Support/Dengê Me/voice-clone/models/mms-variants"
MAX_TEXT = 320
MAX_BODY = 4096


class LabHandler(BaseHTTPRequestHandler):
    def send_content(self, status, content_type, body):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def send_json(self, status, value):
        self.send_content(status, "application/json", json.dumps(value, ensure_ascii=False).encode())

    def do_GET(self):
        if self.path == "/":
            self.send_content(200, "text/html; charset=utf-8", PAGE.read_bytes())
        elif self.path == "/health":
            self.send_json(200, {"ok": True, "voices": dict.fromkeys(self.server.voices, True)})
        else:
            self.send_json(404, {"error": "Unknown route."})

    def do_POST(self):
        if self.path != "/speech":
            self.send_json(404, {"error": "Unknown route."})
            return
        if self.headers.get_content_type() != "application/json":
            self.send_json(415, {"error": "Send the text and voice as JSON."})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if self.headers.get("Transfer-Encoding") or not 0 < length <= MAX_BODY:
                raise ValueError
            payload = json.loads(self.rfile.read(length))
            if (not isinstance(payload, dict) or not {"text", "voice"} <= payload.keys()
                    or payload.keys() - {"text", "voice", "normalize"}):
                raise ValueError
            text = payload["text"]
            voice = payload["voice"]
            normalize = payload.get("normalize", True)
            if not isinstance(normalize, bool):
                raise ValueError
            if not isinstance(text, str) or not 0 < len(text.strip()) <= MAX_TEXT:
                raise ValueError
            if not isinstance(voice, str) or voice not in self.server.voices:
                raise ValueError
        except (UnicodeError, ValueError):
            self.send_json(400, {"error": "Choose a preview voice and enter 1–320 characters."})
            return

        try:
            wav = self.server.generate_clip(voice, text.strip())
            if normalize:
                wav = normalize_loudness(wav)
        except ValueError as error:
            self.send_json(400, {"error": str(error)})
            return
        except (OSError, RuntimeError) as error:
            self.log_error("MMS preview synthesis failed: %s", error)
            self.send_json(503, {"error": "This voice could not generate audio. Try again in a moment."})
            return
        self.send_content(200, "audio/wav", wav)


def main():
    model_dir = Path(os.environ.get("MMS_LAB_MODEL_DIR", MODEL_DIR)).expanduser()
    with ThreadingHTTPServer(("127.0.0.1", 8791), LabHandler) as server:
        server.voices = create_mms_voices(model_dir)
        synthesis_lock = threading.Lock()

        @lru_cache(maxsize=24)
        def generate_clip(voice, text):
            # Compare volume settings with the same generated audio.
            with synthesis_lock:
                return server.voices[voice].generate(text)

        server.generate_clip = generate_clip
        print("MMS voice comparison available at http://127.0.0.1:8791/", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    main()
