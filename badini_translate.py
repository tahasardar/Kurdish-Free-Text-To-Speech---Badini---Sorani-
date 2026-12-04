"""Run the Arabic-script Badini translation preview on loopback."""

import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import re
import threading
from time import perf_counter
from unicodedata import normalize


PAGE = Path(__file__).with_name("badini_translate.html")
MODEL_ID = "arkanit/badini-nllb-translator"
REVISION = "ebe91e5440b2ea77742f9580e3868aed95d58e1b"
MODEL_FILES = (
    "config.json", "generation_config.json", "model.safetensors",
    "sentencepiece.bpe.model", "tokenizer.json", "tokenizer_config.json",
)
# This fine-tune uses NLLB's ckb_Arab language token for Arabic-script Badini.
DIRECTIONS = {
    "badini-to-english": ("ckb_Arab", "eng_Latn"),
    "english-to-badini": ("eng_Latn", "ckb_Arab"),
}
# Common Duhok phrases, using the greeting and café forms in worker/src/language.js.
ENGLISH_TO_BADINI_PHRASES = {
    "hello": "سلاڤ",
    "hi": "سلاڤ",
    "hey": "سلاڤ",
    "hello man": "سلاڤ، برا!",
    "hi man": "سلاڤ، برا!",
    "hey man": "سلاڤ، برا!",
    "hello brother": "سلاڤ، برا!",
    "hi brother": "سلاڤ، برا!",
    "hey brother": "سلاڤ، برا!",
    "hello bro": "سلاڤ، برا!",
    "hi bro": "سلاڤ، برا!",
    "hey bro": "سلاڤ، برا!",
    "how are you": "تو چەوای؟",
    "i want tea": "من چا دڤێت.",
}
BADINI_TO_ENGLISH_PHRASES = {
    "سلاڤ": "Hello",
    "سلاڤ برا": "Hi, brother!",
    "تو چەوای": "How are you?",
    "من چا دڤێت": "I want tea.",
}
PHRASES = {
    "english-to-badini": ENGLISH_TO_BADINI_PHRASES,
    "badini-to-english": BADINI_TO_ENGLISH_PHRASES,
}
SORANI_GREETING = re.compile(r"(?<!\w)سڵاو(?!\w)")
MAX_TEXT = 600
PORT = 8793


class BadiniTranslator:
    def __init__(self):
        self.status = {"status": "loading"}
        self.translation_lock = threading.Lock()

    def load(self):
        try:
            import torch
            from huggingface_hub import snapshot_download
            from huggingface_hub.errors import LocalEntryNotFoundError
            from transformers import AutoModelForSeq2SeqLM, NllbTokenizerFast

            try:
                model_dir = Path(snapshot_download(MODEL_ID, revision=REVISION, local_files_only=True))
            except LocalEntryNotFoundError:
                model_dir = None
            if model_dir is None or not all((model_dir / file).is_file() for file in MODEL_FILES):
                model_dir = Path(snapshot_download(MODEL_ID, revision=REVISION, allow_patterns=MODEL_FILES))

            # Transformers 4 expects a dictionary here. NLLB already registers its language tokens.
            self.tokenizer = NllbTokenizerFast.from_pretrained(
                model_dir, extra_special_tokens={}, local_files_only=True,
            )
            self.model = AutoModelForSeq2SeqLM.from_pretrained(
                model_dir, local_files_only=True, use_safetensors=True, dtype=torch.float16,
            ).eval()
            self.device = "mps" if torch.backends.mps.is_available() else "cpu"
            self.model.to(self.device)
            self.inference_mode = torch.inference_mode
        except Exception as error:
            print(f"The translator could not load: {error}", flush=True)
            self.status = {"status": "error", "error": "The translator could not load. Check the local server log."}
            return
        self.status = {"status": "ready", "device": self.device}
        print(f"{MODEL_ID} is ready on {self.device}.", flush=True)

    def translate(self, text, direction):
        phrase = normalize("NFKC", text).strip().casefold().rstrip(".!?؟…")
        key = " ".join(re.sub(r"[,،]", " ", phrase).split())
        translation = PHRASES[direction].get(key)
        if translation:
            return {"translation": translation, "elapsed_seconds": 0.0, "quality": "phrase"}

        source, target = DIRECTIONS[direction]
        tokenizer = self.tokenizer
        tokenizer.src_lang = source
        inputs = tokenizer(text, return_tensors="pt")
        if inputs["input_ids"].shape[1] > self.model.config.max_position_embeddings:
            raise ValueError("This passage is too long. Try a shorter passage.")

        start = perf_counter()
        with self.inference_mode():
            output = self.model.generate(
                **inputs.to(self.device), forced_bos_token_id=tokenizer.convert_tokens_to_ids(target),
                max_new_tokens=256, use_cache=True,
            )
        translation = tokenizer.decode(output[0], skip_special_tokens=True).strip()
        if not translation:
            raise ValueError("The model returned an empty translation. Try a complete sentence.")
        quality = "model"
        if direction == "english-to-badini":
            quality = "sorani" if SORANI_GREETING.search(normalize("NFKC", translation)) else "review"
        return {
            "translation": translation,
            "elapsed_seconds": round(perf_counter() - start, 2),
            "quality": quality,
        }


class TranslationHandler(BaseHTTPRequestHandler):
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
            self.send_json(200, self.server.translator.status)
        else:
            self.send_json(404, {"error": "Unknown route."})

    def do_POST(self):
        if self.path != "/translate":
            self.send_json(404, {"error": "Unknown route."})
            return
        if self.headers.get_content_type() != "application/json":
            self.send_json(415, {"error": "Send the text and direction as JSON."})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if self.headers.get("Transfer-Encoding") or not 0 < length <= 8192:
                raise ValueError
            payload = json.loads(self.rfile.read(length))
            if not isinstance(payload, dict):
                raise ValueError
            direction = payload.get("direction")
            text = payload.get("text")
            if not isinstance(direction, str) or direction not in DIRECTIONS:
                raise ValueError
            if not isinstance(text, str) or not 0 < len(text.strip()) <= MAX_TEXT:
                raise ValueError
        except (ValueError, RecursionError):
            self.send_json(400, {"error": f"Choose a translation direction and enter up to {MAX_TEXT} characters."})
            return

        translator = self.server.translator
        if translator.status["status"] != "ready":
            self.send_json(503, {"error": translator.status.get("error", "The local translator is loading.")})
            return
        if not translator.translation_lock.acquire(blocking=False):
            self.send_json(429, {"error": "The translator is busy. Try again shortly."})
            return
        try:
            result = translator.translate(text.strip(), direction)
        except ValueError as error:
            self.send_json(422, {"error": str(error)})
        except RuntimeError as error:
            self.log_error("Translation failed: %s", error)
            self.send_json(503, {"error": "The local translator could not finish this request."})
        else:
            self.send_json(200, result)
        finally:
            translator.translation_lock.release()


def main():
    with ThreadingHTTPServer(("127.0.0.1", PORT), TranslationHandler) as server:
        server.translator = BadiniTranslator()
        threading.Thread(target=server.translator.load, daemon=True).start()
        print(f"Badini translation preview: http://127.0.0.1:{PORT}/", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    main()
