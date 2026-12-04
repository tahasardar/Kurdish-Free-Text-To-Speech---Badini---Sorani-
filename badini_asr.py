import io
import os
from pathlib import Path
import threading
import wave

import numpy as np


SAMPLE_RATE = 16000
MIN_FRAMES = SAMPLE_RATE // 4
MAX_FRAMES = SAMPLE_RATE * 30
MAX_AUDIO_BODY = MAX_FRAMES * 2 + 4096
WAV_TYPES = ("audio/wav", "audio/x-wav")
PCM_TYPES = ("audio/pcm", "application/octet-stream")
DEFAULT_MODEL = Path.home() / "Library" / "Application Support" / "Dengê Me" / "voice-clone" / "models" / "asr"


class AsrUnavailable(RuntimeError):
    pass


def decode_audio(content_type, body):
    error_message = "Send 0.25–30 seconds of 16 kHz mono PCM16 audio."
    if content_type in WAV_TYPES:
        try:
            with wave.open(io.BytesIO(body), "rb") as recording:
                frames = recording.getnframes()
                if (recording.getframerate(), recording.getnchannels(), recording.getsampwidth()) != (SAMPLE_RATE, 1, 2):
                    raise ValueError(error_message)
                if not MIN_FRAMES <= frames <= MAX_FRAMES:
                    raise ValueError(error_message)
                body = recording.readframes(frames + 1)
                if len(body) != frames * 2:
                    raise ValueError("The WAV audio is incomplete or invalid.")
        except (wave.Error, EOFError) as error:
            raise ValueError("Send a valid PCM WAV recording.") from error
    if len(body) % 2 or not MIN_FRAMES * 2 <= len(body) <= MAX_FRAMES * 2:
        raise ValueError(error_message)
    return np.frombuffer(body, dtype="<i2").astype(np.float32) / 32768.0


class BadiniAsr:
    def __init__(self):
        self.model_dir = Path(os.environ.get("BADINI_ASR_MODEL_DIR", DEFAULT_MODEL))
        self.lock = threading.Lock()
        self.loaded = None

    def ready(self):
        return all((self.model_dir / name).is_file() for name in (
            "config.json", "model.safetensors", "preprocessor_config.json", "tokenizer_config.json", "vocab.json",
        ))

    def transcribe(self, samples):
        import torch

        if not self.ready():
            raise AsrUnavailable("The local Badini recognition model is unavailable.")
        if not np.any(samples):
            return ""
        with self.lock:
            if self.loaded is None:
                try:
                    from transformers import Wav2Vec2BertForCTC, Wav2Vec2BertProcessor

                    processor = Wav2Vec2BertProcessor.from_pretrained(self.model_dir, local_files_only=True)
                    model = Wav2Vec2BertForCTC.from_pretrained(
                        self.model_dir, local_files_only=True, use_safetensors=True,
                    ).eval()
                except (ImportError, OSError, RuntimeError, ValueError) as error:
                    raise AsrUnavailable("Could not load the local Badini recognition model.") from error
                self.loaded = processor, model

            processor, model = self.loaded
            inputs = processor(samples, sampling_rate=SAMPLE_RATE, return_tensors="pt")
            with torch.inference_mode():
                tokens = model(**inputs).logits.argmax(dim=-1)
            return " ".join(processor.batch_decode(tokens)[0].split())
