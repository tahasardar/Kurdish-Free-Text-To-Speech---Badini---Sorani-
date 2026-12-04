"""Loudness normalization for clips in the local MMS comparison."""

import io
import subprocess
import wave


SAMPLE_RATE = 16000
MINIMUM_FRAMES = SAMPLE_RATE * 2 // 5


def normalize_loudness(wav: bytes) -> bytes:
    """Target -16 LUFS and cap true peak at -1.5 dBTP without changing the WAV format."""
    try:
        with wave.open(io.BytesIO(wav), "rb") as recording:
            if (recording.getnchannels(), recording.getsampwidth(), recording.getframerate()) != (
                1, 2, SAMPLE_RATE,
            ):
                raise ValueError("Loudness normalization requires a 16 kHz mono PCM WAV.")
            frames = recording.getnframes()
            samples = recording.readframes(frames)
    except (wave.Error, EOFError) as error:
        raise ValueError("Loudness normalization requires a valid PCM WAV.") from error
    if len(samples) != frames * 2:
        raise ValueError("The WAV audio is incomplete.")

    # R128 needs 400 ms to measure loudness. Leave shorter and silent clips intact.
    if frames < MINIMUM_FRAMES or not any(samples):
        return wav

    try:
        result = subprocess.run(
            [
                "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error",
                "-f", "s16le", "-ar", str(SAMPLE_RATE), "-ac", "1", "-i", "pipe:0",
                "-af", "loudnorm=I=-16:TP=-1.5", "-ar", str(SAMPLE_RATE),
                "-c:a", "pcm_s16le", "-f", "s16le", "pipe:1",
            ],
            input=samples, capture_output=True, timeout=10, check=True,
        )
    except FileNotFoundError as error:
        raise RuntimeError("FFmpeg is required for loudness normalization.") from error
    except subprocess.TimeoutExpired as error:
        raise RuntimeError("Loudness normalization timed out.") from error
    except (OSError, subprocess.CalledProcessError) as error:
        raise RuntimeError("FFmpeg could not normalize the audio.") from error

    if len(result.stdout) != len(samples):
        raise RuntimeError("Loudness normalization changed the clip length.")

    output = io.BytesIO()
    with wave.open(output, "wb") as recording:
        recording.setnchannels(1)
        recording.setsampwidth(2)
        recording.setframerate(SAMPLE_RATE)
        recording.writeframes(result.stdout)
    return output.getvalue()
