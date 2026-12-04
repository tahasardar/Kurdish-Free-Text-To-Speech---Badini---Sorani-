"""Serve local OmniVoice clips from one model loaded in its own Python environment."""

from contextlib import redirect_stdout
import io
import json
import os
from pathlib import Path
import sys
import traceback
import wave


def serve(model_dir, output):
    import mlx.core as mx
    import numpy as np
    from mlx_audio.tts.models.omnivoice.utils import create_voice_clone_prompt
    from mlx_audio.tts.utils import load_model

    from effect_waveforms import make_effect
    from speech_effects import add_expressions, expression_plan

    device = os.environ.get("DENGEME_OMNI_DEVICE")
    if device in ("cpu", "gpu"):
        mx.set_default_device(mx.cpu if device == "cpu" else mx.gpu)
    model = load_model(model_dir)
    reference_source = None
    reference_tokens = None

    for line in sys.stdin:
        try:
            request = json.loads(line)
            spoken, cues = expression_plan(request["text"])
            voice = {}
            if spoken and request["referenceText"]:
                path = Path(request["referenceAudio"]).resolve(strict=True)
                stat = path.stat()
                source = (path, stat.st_ino, stat.st_size, stat.st_mtime_ns)
                if source != reference_source:
                    tokens = create_voice_clone_prompt(str(path), tokenizer=model.audio_tokenizer, max_duration_s=20.0)
                    mx.eval(tokens)
                    reference_source = source
                    reference_tokens = tokens
                voice = {"ref_tokens": reference_tokens, "ref_text": request["referenceText"]}
            elif request.get("instruct"):
                voice = {"instruct": request["instruct"]}

            rate = model.sample_rate
            samples = np.empty(0, dtype=np.float32)
            if spoken:
                result = next(model.generate(text=spoken, lang_code="kmr", **voice))
                rate = result.sample_rate
                samples = np.asarray(result.audio, dtype=np.float32).reshape(-1)
                if samples.size < rate // 10 or not np.isfinite(samples).all() or not np.any(samples):
                    raise RuntimeError("OmniVoice did not return a playable clip.")
            pitch = {"female": 220, "male": 115}.get(request.get("instruct"), 185)
            samples = add_expressions(samples, rate, cues, make_effect, pitch)
            pcm = (np.clip(samples, -1, 1) * 32767).astype("<i2")

            response = io.BytesIO()
            with wave.open(response, "wb") as audio:
                audio.setnchannels(1)
                audio.setsampwidth(2)
                audio.setframerate(rate)
                audio.writeframes(pcm.tobytes())
            clip = response.getvalue()
        except Exception:
            traceback.print_exc()
            clip = b""

        # Send one length-prefixed WAV per JSON line. A zero length means generation failed.
        output.write(f"{len(clip)}\n".encode("ascii"))
        output.write(clip)
        output.flush()


if __name__ == "__main__":
    response_output = sys.stdout.buffer
    with redirect_stdout(sys.stderr):
        serve(Path(sys.argv[1]).resolve(), response_output)
