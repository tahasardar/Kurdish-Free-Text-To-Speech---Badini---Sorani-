import base64
import hmac
import io
import json
import math
import os
import re
import socket
import subprocess
import tempfile
import threading
import unicodedata
import wave
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import torch
from transformers import AutoTokenizer, VitsModel

if __package__:
    from .badini_asr import AsrUnavailable, BadiniAsr, MAX_AUDIO_BODY, PCM_TYPES, WAV_TYPES, decode_audio
else:
    from badini_asr import AsrUnavailable, BadiniAsr, MAX_AUDIO_BODY, PCM_TYPES, WAV_TYPES, decode_audio


MODEL_NAME = "facebook/mms-tts-kmr-script_arabic"
ORIGINAL_VOICE = "badini_story_m"
FEMALE_STYLE_VOICE = "badini_narrator_f"
VOICES = (ORIGINAL_VOICE, FEMALE_STYLE_VOICE)
SPEAKING_RATE = 0.86
TRAILING_PAUSE_MS = 200
PAUSE_MS = {
    ",": 90, "،": 90, ";": 125, "؛": 125, ":": 125,
    ".": 170, "۔": 170, "!": 170, "?": 170, "؟": 170, "…": 210,
}
PAUSE_WINDOW_MS = 4
SHORT_WORD_MIN_MS = (0, 48, 32)
# Preserve the /h/ in both written forms of Duhok with their usual endings.
WORD_MIN_MS = {
    name + ending: ((1, 64),)
    for name in ("دهوك", "دهۆك")
    for ending in ("", "ا", "ێ", "ی")
}
PUNCTUATION = re.compile(f"[{re.escape(''.join(PAUSE_MS))}]+")
MAX_TEXT = 500
PUBLIC_MAX_BODY = 4096
MAX_REFERENCE_BYTES = 5 * 1024 * 1024
MAX_ENCODED_REFERENCE = (MAX_REFERENCE_BYTES + 2) // 3 * 4
MAX_BODY = MAX_ENCODED_REFERENCE + 8192
BADINI_AI_VOICES = {"ai-female": "female", "ai-male": "male"}
META_AI_VOICES = {"ai-female": FEMALE_STYLE_VOICE, "ai-male": ORIGINAL_VOICE}
INDEX = Path(__file__).with_name("index.html")
OMNI_SCRIPT = Path(__file__).with_name("omni_speech.py")
OMNI_HOME = Path.home() / "Library" / "Application Support" / "Dengê Me" / "voice-clone"
MODEL_CHARACTERS = str.maketrans({"ک": "ك", "ي": "ی", "ى": "ی", "ھ": "ه"})


class VoiceUnavailable(RuntimeError):
    pass


def decode_reference_wav(encoded):
    if not isinstance(encoded, str) or not 0 < len(encoded) <= MAX_ENCODED_REFERENCE:
        raise ValueError("Choose a WAV recording up to 5 MiB.")
    try:
        wav = base64.b64decode(encoded, validate=True)
        with wave.open(io.BytesIO(wav), "rb") as recording:
            frames = recording.getnframes()
            channels = recording.getnchannels()
            rate = recording.getframerate()
            width = recording.getsampwidth()
            if len(wav) > MAX_REFERENCE_BYTES or channels not in (1, 2) or width not in (1, 2, 3, 4):
                raise ValueError
            if not 8000 <= rate <= 192000 or not 0.5 <= frames / rate <= 20:
                raise ValueError
            if len(recording.readframes(frames)) != frames * channels * width:
                raise ValueError
    except (ValueError, wave.Error, EOFError) as error:
        raise ValueError("Choose a mono or stereo PCM WAV between 0.5 and 20 seconds, up to 5 MiB.") from error
    return wav


def badini_voice_options(payload, reference_text):
    voice = payload.get("voice", "custom" if reference_text else "ai-female")
    emotion = payload.get("emotion", "natural")
    if isinstance(voice, str) and voice in BADINI_AI_VOICES:
        if reference_text or "referenceWav" in payload:
            raise ValueError("Choose My own voice to use your own reference recording.")
        if emotion != "natural":
            raise ValueError("Use inline expression markers with an AI voice.")
        return {"instruct": BADINI_AI_VOICES[voice]}
    if voice == "custom":
        if not reference_text:
            raise ValueError("Enter the exact words spoken in your reference recording.")
        if emotion != "natural":
            raise ValueError("Use a recording with the expression you want for your voice.")
        return {"reference_wav": decode_reference_wav(payload["referenceWav"])} if "referenceWav" in payload else {}
    raise ValueError("Choose an AI voice or My own voice from the preview.")


class OmniSpeech:
    def __init__(self, model_variable="OMNI_MODEL_DIR", model_folder="omni-mlx"):
        self.python = Path(os.environ.get("OMNI_PYTHON", OMNI_HOME / "runtime/bin/python"))
        self.model = Path(os.environ.get(model_variable, OMNI_HOME / "models" / model_folder))
        self.reference = Path(os.environ.get("OMNI_REFERENCE_WAV", OMNI_HOME / "sample/omni-reference.wav"))
        self.lock = threading.Lock()
        self.process = None

    def ready(self):
        return self.python.is_file() and all(
            (self.model / name).is_file() for name in (
                "config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json",
                "audio_tokenizer/config.json", "audio_tokenizer/model.safetensors",
            )
        )

    def start(self):
        if self.process is not None and self.process.poll() is None:
            return
        self.close()
        connection, child = socket.socketpair()
        try:
            with child:
                self.process = subprocess.Popen(
                    [str(self.python), str(OMNI_SCRIPT), str(self.model)], stdin=child, stdout=child,
                    env={**os.environ, "HF_HUB_OFFLINE": "1", "HF_HUB_DISABLE_TELEMETRY": "1"},
                )
        except OSError:
            connection.close()
            raise
        connection.settimeout(150)
        self.connection = connection
        self.output = connection.makefile("rb")

    def close(self):
        if self.process is not None:
            self.output.close()
            self.connection.close()
            self.process.kill()
            self.process.wait()
            self.process = None

    def generate(self, text, reference_text, *, reference_wav=None, instruct=None):
        if not self.ready():
            raise VoiceUnavailable("OmniVoice needs its local runtime and model files before it can generate speech.")
        if instruct is not None:
            return self.render(text, "", None, instruct=instruct)
        if reference_wav is not None:
            with tempfile.NamedTemporaryFile(suffix=".wav") as recording:
                recording.write(reference_wav)
                recording.flush()
                return self.render(text, reference_text, recording.name)

        reference_audio = None
        if reference_text:
            if not self.reference.is_file():
                raise VoiceUnavailable("The private OmniVoice reference recording is unavailable on this Mac.")
            reference_audio = str(self.reference)
        return self.render(text, reference_text, reference_audio)

    def render(self, text, reference_text, reference_audio, *, instruct=None):
        request = json.dumps({
            "text": text,
            "referenceText": reference_text,
            "referenceAudio": reference_audio,
            "instruct": instruct,
        })
        with self.lock:
            try:
                self.start()
            except OSError as error:
                raise VoiceUnavailable("The local OmniVoice Python runtime could not start.") from error
            try:
                self.connection.sendall((request + "\n").encode("utf-8"))
                size = int(self.output.readline(20))
                audio = self.output.read(size) if size > 0 else b""
            except TimeoutError as error:
                self.close()
                raise VoiceUnavailable("OmniVoice took too long. Try a shorter sentence.") from error
            except (OSError, ValueError) as error:
                self.close()
                raise VoiceUnavailable("The local OmniVoice process stopped. Try generating again.") from error
            if len(audio) != size:
                self.close()
                raise VoiceUnavailable("The local OmniVoice process stopped. Try generating again.")

        if len(audio) <= 44 or audio[:4] != b"RIFF" or audio[8:12] != b"WAVE":
            raise RuntimeError("OmniVoice returned invalid WAV audio.")
        return audio


def female_style(samples, sample_rate):
    try:
        import parselmouth
    except ImportError as error:
        raise VoiceUnavailable("Install praat-parselmouth to use the female-style local voice.") from error

    if samples.numel() < sample_rate * 0.06:
        return samples
    try:
        sound = parselmouth.Sound(samples.numpy(), sampling_frequency=sample_rate)
        pitch = sound.to_pitch(pitch_floor=70, pitch_ceiling=450)
        if pitch.count_voiced_frames() == 0:
            return samples
        frequencies = pitch.selected_array["frequency"]
        baseline = torch.from_numpy(frequencies[frequencies > 0]).median().item()
        # Some MMS replies already exceed 175 Hz. Avoid lowering those replies.
        target = max(baseline, min(240.0, max(175.0, baseline * 1.20)))
        shifted = parselmouth.praat.call([sound, pitch], "Change gender", 1.10, target, 1.0, 1.0)
    except parselmouth.PraatError as error:
        raise VoiceUnavailable("The female-style local voice could not be generated.") from error
    if shifted.values.shape[1] != samples.numel() or shifted.sampling_frequency != sample_rate:
        raise VoiceUnavailable("The female-style voice returned incompatible speech timing.")
    return torch.from_numpy(shifted.values[0])


def pronunciation_plan(text):
    parts = []
    pauses = {}
    start = 0
    for mark in PUNCTUATION.finditer(text):
        if (
            mark.group() in {".", ",", "،"}
            and mark.start() > 0 and mark.end() < len(text)
            and text[mark.start() - 1].isdecimal() and text[mark.end()].isdecimal()
        ):
            continue
        part = text[start:mark.start()].strip()
        if part:
            parts.append(part)
        if parts:
            duration = max(PAUSE_MS[character] for character in mark.group())
            pauses[len(parts)] = max(pauses.get(len(parts), 0), duration)
        start = mark.end()

    final_part = text[start:].strip()
    if final_part:
        parts.append(final_part)
    boundaries = [
        (len(" ".join(parts[:index])), duration)
        for index, duration in pauses.items() if index < len(parts)
    ]
    return " ".join(parts), boundaries


class SpeechModel:
    word_minimums = WORD_MIN_MS

    def __init__(self, weights=None):
        torch.set_num_threads(4)
        if weights is None:
            weights = os.environ.get("BADINI_MODEL_DIR", MODEL_NAME)
        self.tokenizer = AutoTokenizer.from_pretrained(weights)
        self.model = VitsModel.from_pretrained(weights, use_safetensors=True).eval()
        self.model.speaking_rate = SPEAKING_RATE
        self.sample_rate = self.model.config.sampling_rate
        self.samples_per_frame = math.prod(self.model.config.upsample_rates)
        self.vocabulary = self.tokenizer.get_vocab()
        self.pause_window = max(self.sample_rate * PAUSE_WINDOW_MS // 1000, 2)
        self.pause_fade = np.linspace(0, 1, self.pause_window, dtype=np.float32)
        self.trailing_pause = bytes(self.sample_rate * TRAILING_PAUSE_MS // 1000 * 2)
        self.lock = threading.Lock()

    def prepare_text(self, text):
        text = unicodedata.normalize("NFKC", text).translate(MODEL_CHARACTERS)
        text = " ".join(text.split())
        unsupported = sorted({
            letter for letter in text
            if (letter.isalpha() or letter.isnumeric()) and letter not in self.vocabulary
        })
        if unsupported:
            raise ValueError(f"The local voice cannot read {' '.join(unsupported)}. Use Kurdish spelling and write numbers as words.")
        if not any("\u0600" <= letter <= "\u06ff" and letter in self.vocabulary for letter in text):
            raise ValueError("Enter Northern Kurdish text in Arabic script.")
        return text

    def generate(self, text, voice=ORIGINAL_VOICE):
        if voice not in VOICES:
            raise ValueError("Choose the original or female-style local voice.")
        text = self.prepare_text(text)

        spoken_text, boundaries = pronunciation_plan(text)
        inputs = self.tokenizer(spoken_text, return_tensors="pt")
        token_ids = inputs["input_ids"][0].tolist()
        duration_limits = self.minimum_token_durations(token_ids)
        log_durations = None

        def remember_durations(module, args, output):
            nonlocal log_durations
            if duration_limits:
                positions, milliseconds = zip(*duration_limits)
                positions = list(positions)
                samples = output.new_tensor(milliseconds) * self.sample_rate / 1000
                frames = torch.ceil(samples / self.samples_per_frame)
                # VITS rounds durations up after it applies the speaking rate.
                minimum = ((frames - 0.5) * self.model.speaking_rate).log()
                output[..., positions] = torch.maximum(output[..., positions], minimum)
            log_durations = output
            return output

        with self.lock, torch.inference_mode():
            hook = None
            if boundaries or duration_limits:
                hook = self.model.duration_predictor.register_forward_hook(remember_durations)
            try:
                output = self.model(**inputs)
            finally:
                if hook is not None:
                    hook.remove()

            samples = output.waveform[0].clamp(-1, 1)
            if voice == FEMALE_STYLE_VOICE:
                samples = female_style(samples, self.sample_rate)
            samples = samples.clamp(-1, 1).mul(32767)
            pcm = samples.to(torch.int16).numpy().astype("<i2", copy=False)
            pauses = []
            if boundaries and log_durations is not None:
                pauses = self.aligned_pauses(spoken_text, boundaries, inputs, token_ids, log_durations, pcm)

        audio = bytearray()
        start = 0
        for cut, padding in pauses:
            left, right = cut - self.pause_window, cut + self.pause_window
            if left < start:
                continue
            audio.extend(pcm[start:left].tobytes())
            audio.extend((pcm[left:cut] * self.pause_fade[::-1]).astype("<i2").tobytes())
            audio.extend(bytes(padding * 2))
            audio.extend((pcm[cut:right] * self.pause_fade).astype("<i2").tobytes())
            start = right
        audio.extend(pcm[start:].tobytes())
        audio.extend(self.trailing_pause)

        output = io.BytesIO()
        with wave.open(output, "wb") as wav:
            wav.setnchannels(1)
            wav.setsampwidth(2)
            wav.setframerate(self.sample_rate)
            wav.writeframes(audio)
        return output.getvalue()

    def minimum_token_durations(self, token_ids):
        space = self.vocabulary.get(" ")
        blank = self.tokenizer.pad_token_id if self.tokenizer.add_blank else None
        tokens = []
        word = []
        for index, token in enumerate([*token_ids, space]):
            if token == space:
                if 0 < len(word) < len(SHORT_WORD_MIN_MS):
                    tokens.extend((position, SHORT_WORD_MIN_MS[len(word)]) for position in word)
                elif 4 <= len(word) <= 5:
                    letters = self.tokenizer.convert_ids_to_tokens([token_ids[position] for position in word])
                    tokens.extend((word[index], minimum) for index, minimum in self.word_minimums.get("".join(letters), ()))
                word.clear()
            elif token != blank:
                word.append(index)
        return tokens

    def aligned_pauses(self, text, boundaries, inputs, token_ids, log_durations, pcm):
        mask = inputs["attention_mask"].to(log_durations.dtype)
        # Match the model's duration rounding, including its sampled timing and rate.
        lengths = torch.ceil(
            log_durations.exp().flatten() * mask.flatten() * (1 / self.model.speaking_rate)
        )
        ends = [0, *(lengths.cumsum(0).to(torch.int64) * self.samples_per_frame).tolist()]
        if len(ends) != len(token_ids) + 1 or ends[-1] != len(pcm):
            return []

        separators = {self.vocabulary.get(" ")}
        if self.tokenizer.add_blank:
            separators.add(self.tokenizer.pad_token_id)
        pauses = {}
        for offset, duration in boundaries:
            prefix = self.tokenizer(text[:offset])["input_ids"]
            end = len(prefix)
            if end < 2 or end >= len(token_ids) or token_ids[:end] != prefix:
                continue

            start = end
            while start > 0 and token_ids[start - 1] in separators:
                start -= 1
            while end < len(token_ids) and token_ids[end] in separators:
                end += 1
            if ends[start] == 0 or ends[end] == len(pcm):
                continue

            pause = self.quiet_pause(pcm, ends[start], ends[end], duration)
            if pause is not None:
                cut, padding = pause
                pauses[cut] = max(pauses.get(cut, 0), padding)
        return sorted(pauses.items())

    def quiet_pause(self, pcm, start, end, target_ms):
        # The audible tail can run past the model's separator alignment.
        end = min(end + self.samples_per_frame, len(pcm))
        window = self.pause_window
        end -= (end - start) % window
        blocks = pcm[start:end].astype(np.float32).reshape(-1, window)
        nearby = self.sample_rate * 60 // 1000
        speech = pcm[max(0, start - nearby):end + nearby].astype(np.float32)
        threshold = np.clip(np.sqrt(np.mean(speech ** 2)) * 0.20, 32, 320)
        quiet = np.sqrt(np.mean(blocks ** 2, axis=1)) <= threshold
        edges = np.flatnonzero(np.diff(quiet, prepend=False, append=False))
        first, last = max(zip(edges[::2], edges[1::2]), key=lambda run: run[1] - run[0], default=(0, 0))
        if last - first < 3:
            return None

        quiet_samples = int(last - first) * window
        padding = self.sample_rate * target_ms // 1000 - quiet_samples
        if padding <= 0:
            return None
        cut = start + int(first) * window + quiet_samples // 2
        return cut, padding


class Handler(BaseHTTPRequestHandler):
    def respond(self, status, content_type, body):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def respond_json(self, status, body):
        self.respond(status, "application/json", json.dumps(body).encode())

    def authorized(self, expected):
        supplied = self.headers.get("Authorization", "").encode("latin-1")
        if expected and not hmac.compare_digest(supplied, expected):
            self.respond_json(401, {"error": "Speech access token required."})
            return False
        return True

    def public_access(self):
        if not self.server.public_authorization:
            self.respond_json(503, {"error": "Public speech is unavailable."})
            return False
        return self.authorized(self.server.public_authorization)

    def do_GET(self):
        if self.path == "/health":
            self.respond_json(200, {
                "ok": True, "model": MODEL_NAME, "omniReady": self.server.omni.ready(),
                "omniBadiniReady": self.server.omni_badini.ready(),
                "badiniAsrReady": self.server.badini_asr.ready(),
            })
        elif self.path in ("/", "/public-preview", "/tools"):
            if self.path == "/public-preview" and not self.public_access():
                return
            try:
                page = INDEX.read_bytes()
            except FileNotFoundError:
                self.respond_json(503, {"error": "This page is unavailable."})
                return
            if self.path != "/tools":
                marker = b'data-preview="local"'
                if marker not in page:
                    self.respond_json(503, {"error": "The public preview is unavailable."})
                    return
                page = page.replace(marker, b'data-preview="public"', 1)
            self.respond(200, "text/html; charset=utf-8", page)
        else:
            self.respond_json(404, {"error": "Unknown route."})

    def do_POST(self):
        if self.path in ("/transcribe", "/public-transcribe"):
            self.transcribe_audio()
            return
        if self.path not in ("/speech", "/public-speech"):
            self.respond_json(404, {"error": "Unknown route."})
            return
        public = self.path == "/public-speech"
        if not (self.public_access() if public else self.authorized(self.server.speech_authorization)):
            return

        max_body = PUBLIC_MAX_BODY if public else MAX_BODY
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 < size <= max_body:
                raise ValueError
            payload = json.loads(self.rfile.read(size))
            text = payload.get("text") if isinstance(payload, dict) else None
            if not isinstance(text, str) or not 0 < len(text.strip()) <= MAX_TEXT:
                raise ValueError
        except (UnicodeError, ValueError):
            self.respond_json(400, {"error": f"Send JSON with 1–{MAX_TEXT} characters of text."})
            return

        try:
            engine = payload.get("engine", "meta")
            if public:
                voice = payload.get("voice")
                if (set(payload) != {"engine", "voice", "text"} or engine not in ("meta", "omni-badini")
                        or not isinstance(voice, str) or voice not in BADINI_AI_VOICES):
                    raise ValueError("Choose a speech engine and an AI voice.")
                if not self.server.public_synthesis.acquire(blocking=False):
                    self.respond_json(429, {"error": "The speech server is busy. Try again in a moment."})
                    return
                try:
                    if engine == "meta":
                        audio = self.server.speech.generate(text.strip(), META_AI_VOICES[voice])
                    else:
                        audio = self.server.omni_badini.generate(text.strip(), "", instruct=BADINI_AI_VOICES[voice])
                finally:
                    self.server.public_synthesis.release()
            elif engine == "meta":
                voice = payload.get("voice", ORIGINAL_VOICE)
                if isinstance(voice, str):
                    voice = META_AI_VOICES.get(voice, voice)
                audio = self.server.speech.generate(text.strip(), voice)
            elif engine in ("omni", "omni-badini"):
                reference = payload.get("referenceText", "")
                if not isinstance(reference, str) or len(reference) > 800:
                    raise ValueError("The OmniVoice reference transcript can be up to 800 characters.")
                speech = self.server.omni if engine == "omni" else self.server.omni_badini
                reference = reference.strip()
                options = badini_voice_options(payload, reference) if engine == "omni-badini" else {}
                audio = speech.generate(text.strip(), reference, **options)
            else:
                raise ValueError("Choose one of the speech engines in the preview.")
        except ValueError as error:
            self.respond_json(400, {"error": str(error)})
            return
        except VoiceUnavailable as error:
            self.respond_json(503, {"error": str(error)})
            return
        except RuntimeError as error:
            self.log_error("Speech generation failed: %s", error)
            self.respond_json(500, {"error": "Speech generation failed."})
            return
        self.respond(200, "audio/wav", audio)

    def transcribe_audio(self):
        public = self.path == "/public-transcribe"
        if not (self.public_access() if public else self.authorized(self.server.speech_authorization)):
            return
        content_type = self.headers.get_content_type()
        if content_type not in WAV_TYPES + PCM_TYPES:
            self.respond_json(415, {"error": "Send audio/wav or raw PCM16 audio bytes."})
            return
        try:
            if content_type in PCM_TYPES and (
                self.headers.get_param("rate") not in (None, "16000")
                or self.headers.get_param("channels") not in (None, "1")
            ):
                raise ValueError("Raw PCM16 audio must be 16 kHz mono.")
            size = int(self.headers.get("Content-Length", "0"))
            if self.headers.get("Transfer-Encoding") or not 0 < size <= MAX_AUDIO_BODY:
                raise ValueError("Send an audio recording of up to 30 seconds with a Content-Length.")
            body = self.rfile.read(size)
            if len(body) != size:
                raise ValueError("The audio upload was incomplete.")
            samples = decode_audio(content_type, body)
        except ValueError as error:
            self.respond_json(400, {"error": str(error)})
            return

        try:
            text = self.server.badini_asr.transcribe(samples)
        except AsrUnavailable as error:
            self.respond_json(503, {"error": str(error)})
            return
        except RuntimeError as error:
            self.log_error("Badini transcription failed: %s", error)
            self.respond_json(500, {"error": "Badini transcription failed."})
            return
        self.respond_json(200, {"text": text})


if __name__ == "__main__":
    token = os.environ.get("BADINI_TTS_ACCESS_TOKEN")
    public_token = os.environ.get("BADINI_PUBLIC_TTS_ACCESS_TOKEN")
    public_token_file = os.environ.get("BADINI_PUBLIC_TTS_ACCESS_TOKEN_FILE")
    if not public_token and public_token_file:
        public_token = Path(public_token_file).read_text(encoding="ascii").strip()
    print(f"Loading {MODEL_NAME}", flush=True)
    speech = SpeechModel()
    with ThreadingHTTPServer(("127.0.0.1", 8790), Handler) as server:
        server.speech = speech
        server.omni = OmniSpeech()
        server.omni_badini = OmniSpeech("OMNI_BADINI_MODEL_DIR", "omni-badini")
        server.badini_asr = BadiniAsr()
        server.speech_authorization = f"Bearer {token}".encode("ascii") if token else b""
        server.public_authorization = f"Bearer {public_token}".encode("ascii") if public_token else b""
        server.public_synthesis = threading.BoundedSemaphore(1)
        if server.omni_badini.ready():
            try:
                server.omni_badini.start()
            except OSError as error:
                print(f"Could not preload Badini OmniVoice: {error}", flush=True)
        print("Local Northern Kurdish speech test at http://127.0.0.1:8790", flush=True)
        try:
            server.serve_forever()
        finally:
            for engine in (server.omni, server.omni_badini):
                with engine.lock:
                    engine.close()
