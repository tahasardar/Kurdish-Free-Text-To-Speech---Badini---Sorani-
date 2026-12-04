"""Scale-to-zero public speech origin for Modal."""

from http.server import ThreadingHTTPServer
import os
from pathlib import Path
import sys
import threading

import modal


PORT = 8790
SOURCE = Path(__file__).resolve().parent
REMOTE_SOURCE = Path("/root/local_dev")
REMOTE_META = Path("/models/badini-mms")
REMOTE_OMNI = Path("/models/omni-badini")
PUBLIC_TOKEN = "BADINI_PUBLIC_TTS_ACCESS_TOKEN"
PUBLIC_FILES = (
    "cloud_host.py", "server.py", "badini_asr.py", "index.html", "omni_speech.py",
    "speech_effects.py", "effect_waveforms.py",
    "effect_audio/breath.wav", "effect_audio/chuckle-high.wav", "effect_audio/chuckle-low.wav",
    "effect_audio/cough-high.wav", "effect_audio/cough-low.wav",
    "effect_audio/laugh-high.wav", "effect_audio/laugh-low.wav",
)
META_FILES = (
    "config.json", "model.safetensors", "special_tokens_map.json", "tokenizer_config.json", "vocab.json",
)
OMNI_FILES = (
    "config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json",
    "audio_tokenizer/config.json", "audio_tokenizer/model.safetensors",
    "audio_tokenizer/preprocessor_config.json",
)


def add_files(image, source_directory, target_directory, filenames):
    for filename in filenames:
        image = image.add_local_file(
            (source_directory / filename).resolve(strict=True), str(target_directory / filename),
        )
    return image


gpu = os.environ.get("BADINI_CLOUD_GPU") or None
if gpu not in (None, "L4"):
    raise ValueError("BADINI_CLOUD_GPU must be empty or L4.")
mlx_extra = "cuda12" if gpu else "cpu"
base_image = (
    modal.Image.from_registry("nvidia/cuda:12.8.1-devel-ubuntu24.04", add_python="3.12").entrypoint([])
    if gpu else modal.Image.debian_slim(python_version="3.12")
)
image = (
    base_image
    .apt_install("libgomp1", "libportaudio2")
    .pip_install("torch==2.15.0+cpu", index_url="https://download.pytorch.org/whl/cpu")
    .pip_install(f"mlx[{mlx_extra}]==0.32.4", "mlx-audio==0.6.8", "transformers==5.24.0", "praat-parselmouth==0.4.7")
    .env({
        "PYTHONPATH": str(REMOTE_SOURCE.parent),
        "BADINI_MODEL_DIR": str(REMOTE_META),
        "OMNI_BADINI_MODEL_DIR": str(REMOTE_OMNI),
        "DENGEME_OMNI_DEVICE": "gpu" if gpu else "cpu",
        "HF_HUB_OFFLINE": "1",
        "HF_HUB_DISABLE_TELEMETRY": "1",
    })
)
if modal.is_local():
    local_omni = Path(os.environ.get("OMNI_BADINI_MODEL_DIR") or (
        Path.home() / "Library/Application Support/Dengê Me/voice-clone/models/omni-badini"
    )).expanduser()
    local_meta = Path(os.environ.get("BADINI_MODEL_DIR") or "/tmp/badini-mms-model").expanduser()
    image = add_files(image, SOURCE, REMOTE_SOURCE, PUBLIC_FILES)
    image = add_files(image, local_meta, REMOTE_META, META_FILES)
    image = add_files(image, local_omni, REMOTE_OMNI, OMNI_FILES)

app = modal.App("dengeme-public-speech", include_source=False)


def new_public_origin(host, port):
    from local_dev.server import Handler, OmniSpeech, SpeechModel

    token = os.environ.get(PUBLIC_TOKEN)
    if not token:
        raise RuntimeError(f"Missing {PUBLIC_TOKEN}.")

    class PublicOriginHandler(Handler):
        def do_GET(self):
            if self.path == "/public-preview":
                super().do_GET()
            else:
                self.respond_json(404, {"error": "Unknown route."})

        def do_POST(self):
            if self.path == "/public-speech":
                super().do_POST()
            else:
                self.respond_json(404, {"error": "Unknown route."})

    os.environ["OMNI_PYTHON"] = sys.executable
    badini = OmniSpeech("OMNI_BADINI_MODEL_DIR", "omni-badini")
    if not badini.ready():
        raise RuntimeError("Missing public speech model files.")
    speech = SpeechModel()
    origin = ThreadingHTTPServer((host, port), PublicOriginHandler)
    origin.omni_badini = badini
    origin.speech = speech
    origin.public_authorization = f"Bearer {token}".encode("ascii")
    origin.public_synthesis = threading.BoundedSemaphore(1)
    try:
        badini.start()
    except OSError:
        origin.server_close()
        raise
    return origin


@app.function(
    image=image,
    secrets=[modal.Secret.from_name("denge-me-public-origin", required_keys=[PUBLIC_TOKEN])],
    cpu=(2, 2),
    memory=(4096, 4096),
    gpu=gpu,
    min_containers=0,
    max_containers=1,
    scaledown_window=45,
    timeout=180,
)
@modal.web_server(PORT, startup_timeout=120)
def public_origin():
    origin = new_public_origin("0.0.0.0", PORT)
    threading.Thread(target=origin.serve_forever, daemon=True).start()
