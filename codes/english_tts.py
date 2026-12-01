"""English voice for AuTut: tiny-voca (https://huggingface.co/n4ze3m/tiny-voca), run on the CPU.

Used for the English line AuTut says after the Kannada one at the start of a lesson.
Small (4.5M parameters, ~18 MB checkpoint), about 70x faster than real time on 4 CPU threads,
no GPU memory. Apache-2.0. English only, two voices: "M2" (male, LeLa's default) and "F2" (female), 24 kHz.
Kannada words inside the English are said by the Kannada voice instead (see segments()).

Setup (once, in the lela folder with the venv active). --no-deps keeps pip from touching the
torch / numpy versions vLLM needs (tiny-voca works with torch>=2.4 and numpy>=1.24):
    pip install --no-deps git+https://github.com/n4ze3m/dizione git+https://github.com/n4ze3m/tiny-voca
    hf download n4ze3m/tiny-voca --local-dir models/tiny-voca
        (or: huggingface-cli download n4ze3m/tiny-voca --local-dir models/tiny-voca)
    -> models/tiny-voca/tiny-voca.pt and models/tiny-voca/phonemizer/

If it isn't installed, AuTut just skips the spoken English (the English stays on screen).
"""

from __future__ import annotations

import os
import re
import unicodedata

import numpy as np

_KANNADA = re.compile(r"[ಀ-೿]+")
_EMPTY_PARENS = re.compile(r"\(\s*\)")
_PARENS = re.compile(r"\(\s*([^()]*?)\s*\)")


# Kannada words left in romanized form inside the English, respelled so the English voice says
# them the Kannada way. Only the audio changes; the screen keeps the lesson's spelling.
# "sari" (ಸರಿ, okay) is otherwise read as the English word "sorry": "sah-ree" still came out as
# "sorry" (long "aa", stress on the first part). "suh-ree" gives the short Kannada "a" and puts the
# stress on "ree", which is how ಸರಿ sounds.
EN_RESPELL = {"sari": "suh-ree", "saari": "suh-ree"}
_RESPELL_RX = re.compile(r"\b(" + "|".join(sorted(map(re.escape, EN_RESPELL), key=len, reverse=True)) + r")\b", re.I)


def respell(text: str) -> str:
    """"Say in Kannada the word, saari, ..." -> "Say in Kannada the word, suh-ree, ..." (audio only)."""
    return _RESPELL_RX.sub(lambda m: EN_RESPELL[m.group(1).lower()], text or "")


def speakable(text: str) -> str:
    """AuTut's on-screen English -> a line the English voice can read: no Kannada script,
    no diacritics ("Namaskāra" -> "Namaskara"), "x = y" read as "x, meaning y", one line."""
    text = _KANNADA.sub("", text or "")
    text = unicodedata.normalize("NFKD", text)
    text = "".join(c for c in text if not unicodedata.combining(c))
    text = _EMPTY_PARENS.sub("", text)
    text = _PARENS.sub(r"\1", text)                 # "Say (sari) when ready" -> "Say sari when ready"
    text = text.replace(" = ", ", meaning ").replace("=", ", meaning ")
    text = re.sub(r"\s*\n+\s*", ". ", text)
    text = re.sub(r"\.\s*\.", ".", text)
    text = re.sub(r"([?!])\s*[.;]", r"\1", text)
    text = re.sub(r"\s+([,.;:!?])", r"\1", text)
    return re.sub(r"\s{2,}", " ", text).strip()


def _find_checkpoint(model_dir: str) -> tuple[str, list[str]]:
    """The tiny-voca .pt file, or "" plus every folder searched. Looks in model_dir (and any
    sub-folder), ./models/tiny-voca and ./tiny-voca from where the app was started, and the
    Hugging Face cache (where `hf download` without --local-dir puts it)."""
    here = os.path.dirname(os.path.abspath(__file__))
    dirs = [model_dir, os.path.join(here, "models", "tiny-voca"), os.path.join(os.getcwd(), "models", "tiny-voca"),
            os.path.join(here, "tiny-voca"), os.path.join(os.getcwd(), "tiny-voca")]
    try:
        from huggingface_hub import snapshot_download
        dirs.append(snapshot_download("n4ze3m/tiny-voca", local_files_only=True))
    except Exception:
        pass
    seen = []
    for d in dirs:
        d = os.path.abspath(d)
        if d in seen:
            continue
        seen.append(d)
        found = sorted(os.path.join(root, f) for root, _, files in os.walk(d) for f in files if f.endswith(".pt"))
        if found:  # prefer tiny-voca.pt, else the first .pt there
            named = [f for f in found if os.path.basename(f) == "tiny-voca.pt"]
            return (named or found)[0], seen
    return "", seen


def _find_phonemizer(start: str) -> str:
    """The phonemizer/ data folder next to (or above) the checkpoint."""
    d = os.path.dirname(start)
    for _ in range(3):
        if os.path.isdir(os.path.join(d, "phonemizer")):
            return os.path.join(d, "phonemizer")
        d = os.path.dirname(d)
    return ""


_KN_RUN = re.compile(r"[\u0C80-\u0CFF][\u0C80-\u0CFF\s.,!?]*(?:\s*\([^()]*\))?")


def _letters(text: str) -> str:
    """"Idu yāva ūru?" -> "iduyavauru": letters only, no accents, no doubled letters, for comparing romanizations."""
    text = unicodedata.normalize("NFKD", text or "")
    letters = re.sub(r"[^a-z]", "", "".join(c for c in text if not unicodedata.combining(c)).lower())
    return re.sub(r"(.)\1+", r"\1", letters)   # "yaava" and "yāva" both -> "yava"


def _roman(kn: str) -> str:
    from translit import transliterate
    return transliterate(kn)


# A one-word English piece between Kannada pieces ("Ask" in "Ask ಸ್ವಾಮಿ, ಇದು ಯಾವ ಊರು?") comes out
# of tiny-voca husky and hard to make out; a few more words give it a normal voice.
SHORT_EN = {"say": "Please say", "ask": "Please ask", "ask e.g.": "For example, please ask",
            "ready? say": "Ready? Please say", "reply": "Please reply", "answer": "Please answer",
            "tell": "Please tell", "or": "or else", "and": "and also", "e.g.": "for example"}


def _fill_short(piece: str) -> str:
    """". Ask" -> "Please ask", "Well done. Say" -> "Well done. Please say": a one-word sentence
    (or the whole piece) right before Kannada, wherever it comes in AuTut's English."""
    piece = piece.lstrip(" .,;:")    # the full stop that ended the sentence before the Kannada
    head, tail = re.match(r"^(.*[.!?;:]\s+)?(.*)$", piece, re.S).groups()
    key = tail.lower().strip(" ,;:")
    if key in SHORT_EN:
        return (head or "") + SHORT_EN[key]
    return SHORT_EN.get(piece.lower().strip(" ,;:"), piece)


def segments(text: str, phrases: dict | None = None) -> list[tuple[str, str]]:
    """Split AuTut's English into [("en", words) | ("kn", Kannada script)], so Kannada words are
    spoken by the Kannada voice and only real English goes to tiny-voca (which mangles Kannada).
    Kannada script in the text ("Say ಸರಿ (sari)") becomes a "kn" piece and its "(roman)" is dropped;
    a romanized phrase from `phrases` ({"Namaskāra": "ನಮಸ್ಕಾರ"}) is swapped for its Kannada."""
    text = re.sub(r"\s*\n+\s*", ". ", text or "")
    spans = []   # (start, end, Kannada to say, English to say right after it)
    for m in _KN_RUN.finditer(text):
        kn, _, paren = m.group(0).partition("(")
        gloss = paren.rstrip(") ").split(",", 1)[1].strip() if "," in paren else ""   # "(nanna, my)" -> "my"
        if gloss and _letters(gloss) in _letters(_roman(kn)):
            gloss = ""   # "(swāmi, idu yāva ūru?)": the comma is inside the romanization, no gloss
        spans.append((m.start(), m.end(), kn.strip(" .,!?"), gloss))
    for roman, kn in sorted((phrases or {}).items(), key=lambda kv: -len(kv[0])):
        if not roman.strip():
            continue
        for m in re.finditer(r"(?<![\w])" + re.escape(roman.strip(" .,!?")) + r"(?![\w])", text, re.IGNORECASE):
            if not any(a < m.end() and m.start() < b for a, b, _, _ in spans):
                spans.append((m.start(), m.end(), kn, ""))
    out, at = [], 0
    for a, b, kn, gloss in sorted(spans):
        if a > at:
            out.append(("en", text[at:a]))
        out.append(("kn", kn))
        if gloss:
            out.append(("en", f"meaning {gloss}."))   # "ನನ್ನ, meaning my.": one word alone sounds husky
        at = b
    out.append(("en", text[at:]))
    from translit import transliterate

    merged = []
    for lang, piece in out:
        if lang == "en":
            piece = piece.replace("(", " ").replace(")", " ")
            if merged and merged[-1][0] == "kn":   # "ಇವರು ivaru": the Kannada voice already said it
                roman = speakable(transliterate(merged[-1][1])).lower().strip(" .,!?")
                head = speakable(piece)
                if roman and head.lower().startswith(roman):
                    piece = head[len(roman):]
        piece = speakable(piece) if lang == "en" else piece.strip()
        if lang == "en" and not re.search(r"[A-Za-z0-9]", piece):
            continue
        if lang == "kn" and not piece:
            continue
        if lang == "en":
            piece = _fill_short(piece)
        merged.append((lang, piece))
    return merged


def finish_line(line: str) -> str:
    """End every line as a finished sentence: "our," -> "our." and "their" -> "their.", and
    pause at every colon.
    tiny-voca reads a trailing comma (or no full stop) as "more to come" and lets the last sound
    trail off, which is worst on a single short word ("our" came out as "ou")."""
    line = (line or "").strip().rstrip(",;:- ").strip()
    # tiny-voca runs straight through a colon ("Grammar: going, will go, went"); a full stop gives
    # the pause: "Grammar. Going, will go, went." (Times like 10:30 have no space and are kept.)
    line = re.sub(r":\s+(\w)", lambda m: ". " + m.group(1).upper(), line)
    if line and line[-1] not in ".!?":
        line += "."
    return line


TAIL_SECS = 0.3    # silence after each English clip, so the player never clips the last sound
FADE_SECS = 0.02   # a very short fade at the very end only, to avoid a click


def end_cleanly(wave: np.ndarray, sample_rate: int) -> np.ndarray:
    """Fade the last 20 ms (not the word) and add a short silence after the clip."""
    if not len(wave):
        return wave
    n = min(len(wave), int(FADE_SECS * sample_rate))
    wave = wave.copy()
    wave[-n:] *= np.linspace(1.0, 0.0, n, dtype=np.float32)
    return np.concatenate([wave, np.zeros(int(TAIL_SECS * sample_rate), dtype=np.float32)])


class EnglishTTS:
    def __init__(self, model_dir: str, voice: str = "M2", speed: float = 0.8,
                 pitch_shift: float = -0.1, volume: float = 0.7):
        """pitch_shift: added to log pitch (0.058 is about one semitone; -0.1 is a little deeper).
        volume: loudness relative to tiny-voca's normal level (0.7 = quieter than the Kannada voice)."""
        ckpt, searched = _find_checkpoint(model_dir)
        if not ckpt:
            raise FileNotFoundError("no tiny-voca .pt checkpoint in " + ", ".join(searched)
                                    + " (set LELA_TINYVOCA_DIR to the folder hf download wrote; see english_tts.py)")
        phon = _find_phonemizer(ckpt)
        if phon:
            os.environ.setdefault("DIZIONE_DATA", phon)  # must be set before dizione loads
        print(f"[Init] tiny-voca checkpoint {ckpt}" + (f", phonemizer {phon}" if phon else ", no phonemizer/ folder found"))
        from tiny_voca.infer import load_model, match_frontend
        from tiny_voca.text import FRONTEND_VARIABLE

        if FRONTEND_VARIABLE not in os.environ:
            match_frontend(ckpt)                        # the phonemizer the checkpoint was trained with
        self.model = load_model(ckpt, "cpu")
        self.voice = voice if voice in self.model.config.speakers else self.model.config.speakers[0]
        self.speed, self.pitch_shift, self.volume = speed, pitch_shift, volume
        self.sample_rate = self.model.config.sample_rate

    def __call__(self, text: str) -> np.ndarray:
        """English text -> float32 mono at self.sample_rate (empty if nothing could be read)."""
        import torch
        from tiny_voca.infer import speak_text
        from tiny_voca.text import NothingToPronounce

        line = finish_line(respell(speakable(text)))
        if not line:
            return np.zeros(0, dtype=np.float32)
        try:
            with torch.inference_mode():
                wave, _ = speak_text(self.model, line, self.voice, self.speed, self.pitch_shift)
        except NothingToPronounce:
            return np.zeros(0, dtype=np.float32)
        return end_cleanly((wave.numpy() * self.volume).astype(np.float32), self.sample_rate)
