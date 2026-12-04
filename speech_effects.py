"""Place nonverbal sounds in a single, continuous speech render."""

import re

import numpy as np


EXPRESSION_TAG = re.compile(r"\\?<(laugh|chuckle|cough|breath)>", re.IGNORECASE)
PAUSE_MARKS = ".!?؟۔،,؛;…:"
EFFECT_LEVEL = {"laugh": 0.95, "chuckle": 0.75, "cough": 1.0, "breath": 0.62}


def expression_plan(text):
    parts = EXPRESSION_TAG.split(text)
    if len(parts) == 1:
        return text, []

    spoken = parts[0].strip()
    units = sum(character.isalnum() for character in spoken)
    cues = []
    for name, fragment in zip(parts[1::2], parts[2::2]):
        cues.append((name.lower(), units))
        fragment = fragment.strip()
        if spoken and fragment:
            if spoken[-1] not in PAUSE_MARKS and fragment[0] not in PAUSE_MARKS:
                spoken += "،"
            if fragment[0] not in PAUSE_MARKS:
                spoken += " "
        spoken += fragment
        units += sum(character.isalnum() for character in fragment)

    return spoken, [(name, offset / units if units else 0.0) for name, offset in cues]


def quiet_points(samples, rate):
    block = max(1, rate // 100)
    frames = samples[:len(samples) // block * block].reshape(-1, block)
    if len(frames) == 0:
        return np.asarray([0, len(samples)]), 0, len(samples)

    energy = np.sqrt(np.mean(frames ** 2, axis=1))
    quiet = energy <= max(0.0015, float(energy.max()) * 0.12)
    edges = np.flatnonzero(np.diff(quiet, prepend=False, append=False))
    internal = [(start + end) * block // 2 for start, end in zip(edges[::2], edges[1::2])
                if start > 0 and end < len(frames) and end - start >= 2]
    voiced = np.flatnonzero(~quiet)
    start, end = (voiced[0] * block, (voiced[-1] + 1) * block) if voiced.size else (0, len(samples))
    return np.asarray([0, *internal, len(samples)]), start, end


def nearby_pitch(samples, cut, rate, default):
    around = rate * 3 // 10
    width = rate // 20
    vicinity = samples[max(0, cut - around):cut + around]
    frames = [vicinity[start:start + width] for start in range(0, len(vicinity) - width + 1, width // 2)]
    if not frames:
        return default
    frame = max(frames, key=lambda item: np.dot(item, item))
    frame = frame - frame.mean()
    correlation = np.correlate(frame, frame, mode="full")[width - 1:]
    if correlation[0] <= 1e-6:
        return default
    lags = np.arange(rate // 340, rate // 70 + 1)
    peaks = lags[(correlation[lags] >= correlation[lags - 1]) & (correlation[lags] > correlation[lags + 1])]
    if peaks.size == 0:
        return default
    strong = peaks[correlation[peaks] >= max(correlation[0] * 0.35, correlation[peaks].max() * 0.83)]
    return rate / int(strong[0]) if strong.size else default


def add_expressions(samples, rate, cues, make_effect, default_pitch=165):
    if not cues:
        return samples

    points, speech_start, speech_end = quiet_points(samples, rate)
    voice_level = float(np.percentile(np.abs(samples), 95)) if samples.size else 0.16
    level = float(np.clip(voice_level, 0.09, 0.35))
    output = []
    start = 0
    fade_width = rate * 4 // 1000
    needs_fade_in = False
    for name, position in cues:
        if position == 0:
            cut = 0
        elif position == 1:
            cut = len(samples)
        else:
            candidates = points[points >= start]
            estimate = speech_start + position * (speech_end - speech_start)
            cut = int(candidates[np.argmin(np.abs(candidates - estimate))])

        if cut > start:
            speech = samples[start:cut].copy()
            width = min(fade_width, len(speech) // 2)
            if width:
                fade = np.linspace(0, 1, width)
                if needs_fade_in:
                    speech[:width] *= fade
                if cut < len(samples):
                    speech[-width:] *= fade[::-1]
            output.append(speech)
        pitch = nearby_pitch(samples, cut, rate, default_pitch) if name != "breath" else default_pitch
        output.append(make_effect(name, rate, pitch) * (level * EFFECT_LEVEL[name]))
        start = cut
        needs_fade_in = True

    tail = samples[start:].copy()
    width = min(fade_width, len(tail))
    if width:
        tail[:width] *= np.linspace(0, 1, width)
    output.append(tail)
    return np.concatenate(output)
