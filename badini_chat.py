"""Run the Badini Chat 1.1B preview on loopback."""

import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import re
import threading
from time import perf_counter


PAGE = Path(__file__).with_name("badini_chat.html")
MODEL_ID = "bjarsalih/badini-chat"
REVISION = "c1b451f6d0647c1ba5eeb3c2b641eb56537af44f"
MODEL_FILES = (
    "config.json", "generation_config.json", "model.safetensors",
    "tokenizer.json", "tokenizer_config.json", "chat_template.jinja",
)
SYSTEM_PROMPT = "تۆ یارمەتیدەرەکێ زیرەکى بادینییە. بەرسڤێن خۆ ب زمانێ کوردى بادینى بدە."
ROLE_MARKER = re.compile(r"<\|(?:system|user|assistant)\|>")
MAX_NEW_TOKENS = 160
MAX_REQUEST_BYTES = 160 * 1024
PORT = 8792


class LocalChat:
    def __init__(self):
        self.status = {"status": "loading"}
        self.generation_lock = threading.Lock()

    def load(self):
        try:
            import torch
            from huggingface_hub import snapshot_download
            from huggingface_hub.errors import LocalEntryNotFoundError
            from transformers import AutoModelForCausalLM, AutoTokenizer

            try:
                model_dir = Path(snapshot_download(MODEL_ID, revision=REVISION, local_files_only=True))
            except LocalEntryNotFoundError:
                model_dir = None
            if model_dir is None or not all((model_dir / file).is_file() for file in MODEL_FILES):
                model_dir = Path(snapshot_download(MODEL_ID, revision=REVISION, allow_patterns=MODEL_FILES))

            self.tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
            self.template = (model_dir / "chat_template.jinja").read_text(encoding="utf-8")
            self.model = AutoModelForCausalLM.from_pretrained(
                model_dir, local_files_only=True, use_safetensors=True, dtype=torch.float16,
            ).eval()
            self.device = "mps" if torch.backends.mps.is_available() else "cpu"
            self.model.to(self.device)
            self.inference_mode = torch.inference_mode
        except Exception as error:
            print(f"Badini Chat could not load: {error}", flush=True)
            self.status = {"status": "error", "error": "Badini Chat could not load. Check the local server log."}
            return
        self.status = {"status": "ready", "device": self.device}
        print(f"{MODEL_ID} is ready on {self.device}.", flush=True)

    def reply(self, messages):
        input_limit = self.model.config.max_position_embeddings - MAX_NEW_TOKENS
        system = {"role": "system", "content": SYSTEM_PROMPT}
        while True:
            inputs = self.tokenizer.apply_chat_template(
                [system, *messages], chat_template=self.template,
                add_generation_prompt=True, return_tensors="pt", return_dict=True,
            )
            input_length = inputs["input_ids"].shape[1]
            if input_length <= input_limit:
                break
            if len(messages) == 1:
                raise ValueError("This message is too long for Badini Chat.")
            messages = messages[2:]

        start = perf_counter()
        with self.inference_mode():
            output = self.model.generate(
                **inputs.to(self.device), max_new_tokens=MAX_NEW_TOKENS,
                do_sample=True, temperature=0.7, top_p=0.9, repetition_penalty=1.3,
                pad_token_id=self.tokenizer.eos_token_id,
                stop_strings=["<|system|>", "<|user|>", "<|assistant|>"], tokenizer=self.tokenizer,
            )
        decoded = self.tokenizer.decode(output[0, input_length:], skip_special_tokens=True)
        reply = ROLE_MARKER.split(decoded, maxsplit=1)[0].strip()
        if not reply:
            raise ValueError("The model sent an empty reply. Try rephrasing your message.")
        return {"reply": reply, "elapsed_seconds": round(perf_counter() - start, 2)}


def parse_messages(payload):
    messages = payload.get("messages") if isinstance(payload, dict) else None
    if not isinstance(messages, list) or len(messages) not in range(1, 14, 2):
        raise ValueError("Send a conversation with up to 13 messages, ending with your message.")
    conversation = []
    for index, message in enumerate(messages):
        role = "assistant" if index % 2 else "user"
        limit = 1500 if role == "assistant" else 600
        if not isinstance(message, dict) or message.get("role") != role:
            raise ValueError("Conversation history must alternate between you and the model.")
        content = message.get("content")
        if not isinstance(content, str) or not 0 < len(content.strip()) <= limit:
            raise ValueError(f"The {role} message must be between 1 and {limit} characters.")
        conversation.append({"role": role, "content": content.strip()})
    return conversation


class ChatHandler(BaseHTTPRequestHandler):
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
            self.send_json(200, self.server.chat.status)
        else:
            self.send_json(404, {"error": "Unknown route."})

    def do_POST(self):
        if self.path != "/chat":
            self.send_json(404, {"error": "Unknown route."})
            return
        if self.headers.get_content_type() != "application/json":
            self.send_json(415, {"error": "Send the conversation as JSON."})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if self.headers.get("Transfer-Encoding") or not 0 < length <= MAX_REQUEST_BYTES:
                raise ValueError("The conversation request is too large or empty.")
            payload = json.loads(self.rfile.read(length))
        except (ValueError, RecursionError):
            self.send_json(400, {"error": "Send a valid conversation as JSON."})
            return
        try:
            messages = parse_messages(payload)
        except ValueError as error:
            self.send_json(400, {"error": str(error)})
            return

        chat = self.server.chat
        if chat.status["status"] != "ready":
            self.send_json(503, {"error": chat.status.get("error", "The local model is loading.")})
            return
        if not chat.generation_lock.acquire(blocking=False):
            self.send_json(429, {"error": "The model is answering another message. Try again shortly."})
            return
        try:
            response = chat.reply(messages)
        except ValueError as error:
            self.send_json(422, {"error": str(error)})
        except RuntimeError as error:
            self.log_error("Badini Chat generation failed: %s", error)
            self.send_json(503, {"error": "The local model could not finish this reply."})
        else:
            self.send_json(200, response)
        finally:
            chat.generation_lock.release()


def main():
    with ThreadingHTTPServer(("127.0.0.1", PORT), ChatHandler) as server:
        server.chat = LocalChat()
        threading.Thread(target=server.chat.load, daemon=True).start()
        print(f"Badini Chat preview: http://127.0.0.1:{PORT}/", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    main()
