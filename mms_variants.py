"""Local MMS checkpoint comparison with Badini reading rules."""

import re
import threading
import unicodedata
from pathlib import Path

import torch

from .server import PAUSE_MS, SpeechModel, VoiceUnavailable


ARABIC_WORD = re.compile(r"[\u0621-\u063a\u0641-\u0650\u0671-\u06d3\u06d5]+")
NORMALIZE = str.maketrans({
    "ك": "ک", "ي": "ی", "ى": "ی", "ھ": "ه", "ة": "ە", "ۀ": "ە",
    "ٱ": "ا", "آ": "ا", "أ": "ا", "إ": "ا", "ؤ": "و",
    "’": "'", "ʼ": "'", "ـ": None, "\u200c": None, "\u200d": None,
    "\u200e": None, "\u200f": None,
})
WRITTEN_VOWELS = set("اەێۆَُِ")
LATIN_VOWELS = set("aeêiîouû")
ISOLATED_DAL = re.compile(rf"د([\s{re.escape(''.join(PAUSE_MS))}]*)")
ARABIC_TO_LATIN = str.maketrans({
    "ا": "a", "ە": "e", "ێ": "ê", "ۆ": "o", "َ": "a", "ُ": "u", "ِ": "i",
    "ب": "b", "پ": "p", "ت": "t", "ج": "c", "چ": "ç", "د": "d", "ر": "r",
    "ڕ": "r", "ز": "z", "ژ": "j", "س": "s", "ش": "ş", "ف": "f", "ڤ": "v",
    "ق": "q", "ک": "k", "گ": "g", "ل": "l", "ڵ": "l", "م": "m", "ن": "n",
    "ه": "h", "ح": "h", "خ": "x", "غ": "x", "ع": "'", "ء": "'", "ث": "s",
    "ذ": "z", "ص": "s", "ض": "z", "ط": "t", "ظ": "z",
})
# The Library of Congress mapping uses ԛ and ԝ. This checkpoint expects q and w.
# https://wwws.loc.gov/catdir/cpso/romanization/kurdish.pdf
LATIN_TO_CYRILLIC = str.maketrans({
    "a": "а", "b": "б", "c": "щ", "ç": "ч", "d": "д", "e": "ә", "ê": "е",
    "f": "ф", "g": "г", "h": "һ", "i": "ь", "î": "и", "j": "ж", "k": "к",
    "l": "л", "m": "м", "n": "н", "o": "о", "p": "п", "r": "р", "s": "с",
    "ş": "ш", "t": "т", "u": "ӧ", "û": "у", "v": "в", "x": "х", "y": "й",
    "z": "з", "ԛ": "q", "ԝ": "w",
})
# The Cyrillic voice can shorten the consonants in divêt enough to obscure the final t.
CYRILLIC_WORD_MINIMUMS = {"дьвет": ((2, 112), (4, 128))}

# Short i is normally unwritten. Preserve the local readings of common words.
BADINI_READINGS = {
    "سلاڤ": "silav",
    "ئەز": "ez", "ئەو": "ew", "ئەڤ": "ev", "ئەڤرۆ": "evro",
    "من": "min", "مە": "me", "تو": "tu", "تە": "te", "وی": "wî", "وێ": "wê",
    "هون": "hûn", "هوون": "hûn", "ژ": "ji", "د": "di", "ل": "li", "ب": "bi",
    "و": "û", "دا": "da", "چەوای": "çewayî", "چاوانی": "çawanî",
    "چەوانی": "çewanî", "چەوا": "çewa", "چاوا": "çawa",
    "ناڤێ": "navê", "ناڤ": "nav", "دلشاد": "dilşad", "دلشادە": "dilşade",
    "باشم": "başim", "باشی": "başî", "سوپاس": "supas", "چیە": "çiye",
    "دهوک": "dihok", "دهۆک": "dihok", "دهوکێ": "dihokê", "دهۆکێ": "dihokê",
    "دهوکا": "dihoka", "دهۆکا": "dihoka", "زاخۆ": "zaxo", "ئامێدی": "amêdî",
    "ئاکرێ": "akrê", "بخێر": "bixêr", "بێی": "bêyî", "دڤێت": "divêt",
    "دڤێم": "divêm", "دبێژی": "dibêjî", "دبینیت": "dibînit",
    "نیاسینا": "niyasîna", "ناسینا": "nasîna", "دیت": "dît", "ببورە": "bibore",
    "دشێی": "dişêyî", "بێژی": "bêjî", "چم": "çim", "دوو": "dû",
    "خۆشحالم": "xoşhalim", "چەند": "çend", "چوون": "çûn", "چوو": "çû",
}


def latin_word(word):
    if word in BADINI_READINGS:
        return BADINI_READINGS[word]

    letters = []
    index = 0
    while index < len(word):
        letter = word[index]
        following = word[index + 1:index + 2]
        previous = letters[-1] if letters else ""
        if letter == "و" and following == "و":
            letters.append("û")
            index += 2
            continue
        if letter == "ئ":
            if following not in WRITTEN_VOWELS and following not in {"و", "ی"}:
                letters.append("i" if not previous else "'")
        elif letter in {"و", "ی"}:
            is_glide = index == 0 or previous in LATIN_VOWELS or following in WRITTEN_VOWELS
            if letter == "و":
                letters.append("w" if is_glide else "u")
            else:
                letters.append("y" if is_glide else "î")
        else:
            letters.append(letter.translate(ARABIC_TO_LATIN))
        index += 1

    reading = "".join(letters)
    # An entirely unvocalized consonant string needs a readable fallback.
    if reading.isalpha() and not any(letter in LATIN_VOWELS for letter in reading):
        return "i".join(letters)
    return reading


def transliterate(text, script):
    """Convert Badini Arabic input or use an explicit spelling in the target script."""
    if script not in {"latin", "cyrillic"}:
        raise ValueError("Choose Latin or Cyrillic for transliteration.")
    text = unicodedata.normalize("NFKC", text).translate(NORMALIZE).casefold()
    text = "".join(
        character for character in text
        if not unicodedata.category(character).startswith("M") or character in WRITTEN_VOWELS
    )
    text = ARABIC_WORD.sub(lambda match: latin_word(match.group()), text)
    if script == "cyrillic":
        text = text.translate(LATIN_TO_CYRILLIC)
    return " ".join(text.split())


class ArabicPreviewSpeechModel(SpeechModel):
    def generate(self, text):
        letter = ISOLATED_DAL.fullmatch(text.strip())
        if letter is None:
            return super().generate(text)
        # VITS samples its output. Reuse the checked pronunciation for this letter exercise.
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(101)
            return super().generate("دال" + letter[1])


class VariantSpeechModel(SpeechModel):
    def __init__(self, weights, script):
        super().__init__(weights)
        self.script = script
        self.word_minimums = CYRILLIC_WORD_MINIMUMS if script == "cyrillic" else {}

    def prepare_text(self, text):
        text = transliterate(text, self.script)
        unsupported = sorted({
            letter for letter in text
            if (letter.isalpha() or letter.isnumeric()) and letter not in self.vocabulary
        })
        if unsupported:
            raise ValueError(
                f"The {self.script} voice cannot read {' '.join(unsupported)}. "
                "Use Kurdish spelling and write numbers as words."
            )
        if not any(letter.isalpha() and letter in self.vocabulary for letter in text):
            raise ValueError("Enter Northern Kurdish text.")
        return text


class MmsVoice:
    def __init__(self, script, weights):
        self.script = script
        self.weights = weights
        self.load_lock = threading.Lock()
        self.model = None

    def generate(self, text):
        with self.load_lock:
            if self.model is None:
                if isinstance(self.weights, Path) and not (self.weights / "model.safetensors").is_file():
                    raise VoiceUnavailable(f"The {self.script} MMS checkpoint is not downloaded yet.")
                if self.script == "arabic":
                    self.model = ArabicPreviewSpeechModel(self.weights)
                else:
                    self.model = VariantSpeechModel(self.weights, self.script)
        return self.model.generate(text)


def create_mms_voices(model_root):
    root = Path(model_root).expanduser()
    arabic = root / "arabic"
    return {
        "arabic": MmsVoice("arabic", arabic if arabic.is_dir() else None),
        "latin": MmsVoice("latin", root / "latin"),
        "cyrillic": MmsVoice("cyrillic", root / "cyrillic"),
    }
