"""Load the locally bundled vocal effects at the speech sample rate."""

from functools import lru_cache
from pathlib import Path
import wave

import numpy as np


EFFECT_DIRECTORY = Path(__file__).with_name("effect_audio")
SOURCE_RATE = 24000


@lru_cache(maxsize=7)
def load_effect(filename):
    with wave.open(str(EFFECT_DIRECTORY / filename), "rb") as audio:
        if (audio.getnchannels(), audio.getsampwidth(), audio.getframerate()) != (1, 2, SOURCE_RATE):
            raise ValueError(f"Unexpected audio format for {filename}.")
        return np.frombuffer(audio.readframes(audio.getnframes()), dtype="<i2").astype(np.float32) / 32768


def make_effect(name, rate, pitch):
    if name != "breath":
        variant = "high" if pitch >= 170 else "low"
        name = f"{name}-{variant}"
    samples = load_effect(f"{name}.wav")
    if rate == SOURCE_RATE:
        return samples
    positions = np.arange(round(len(samples) * rate / SOURCE_RATE)) * SOURCE_RATE / rate
    return np.interp(positions, np.arange(len(samples)), samples).astype(np.float32)
