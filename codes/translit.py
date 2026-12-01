"""Kannada script -> English-letter (Latin) transliteration for learners.

Self-contained (no dependencies) so every romanized line in the app comes from one
place and is spelled the same way: what LeLa says, the hints, and what the student said.

Style: Kannada diacritics. Long vowels carry a macron (nānu, chennāgiddīni) because length changes
meaning in Kannada; retroflex consonants carry a dot (ṭ ḍ ṇ ḷ); ಚ/ಶ/ಷ are written ch/sh/sh so they
read naturally in English.
transliterate(text, ascii_only=True) gives the folded form used for comparing sounds: no marks,
long and short vowels written the same ("nanu").
plain_roman() turns the diacritic spelling into plain letters with doubled vowels (naanu); it is
only used for the English voice now, not for anything shown on screen.
roman_view() turns a line that mixes Kannada script and English into English letters only.
"""

import re
import unicodedata

VOWELS = {
    "ಅ": "a", "ಆ": "ā", "ಇ": "i", "ಈ": "ī", "ಉ": "u", "ಊ": "ū", "ಋ": "ru", "ೠ": "rū",
    "ಌ": "lu", "ಎ": "e", "ಏ": "ē", "ಐ": "ai", "ಒ": "o", "ಓ": "ō", "ಔ": "au",
}
SIGNS = {
    "ಾ": "ā", "ಿ": "i", "ೀ": "ī", "ು": "u", "ೂ": "ū", "ೃ": "ru", "ೄ": "rū",
    "ೆ": "e", "ೇ": "ē", "ೈ": "ai", "ೊ": "o", "ೋ": "ō", "ೌ": "au",
}
CONSONANTS = {
    "ಕ": "k", "ಖ": "kh", "ಗ": "g", "ಘ": "gh", "ಙ": "ng",
    "ಚ": "ch", "ಛ": "chh", "ಜ": "j", "ಝ": "jh", "ಞ": "ny",
    "ಟ": "ṭ", "ಠ": "ṭh", "ಡ": "ḍ", "ಢ": "ḍh", "ಣ": "ṇ",
    "ತ": "t", "ಥ": "th", "ದ": "d", "ಧ": "dh", "ನ": "n",
    "ಪ": "p", "ಫ": "ph", "ಬ": "b", "ಭ": "bh", "ಮ": "m",
    "ಯ": "y", "ರ": "r", "ಱ": "r", "ಲ": "l", "ವ": "v",
    "ಶ": "sh", "ಷ": "sh", "ಸ": "s", "ಹ": "h", "ಳ": "ḷ", "ೞ": "ḻ",
}
NUKTA_CONSONANTS = {"ಫ": "f", "ಜ": "z"}  # ಫ಼ ಜ಼ in loanwords
VIRAMA, ANUSVARA, VISARGA, NUKTA, AVAGRAHA = "್", "ಂ", "ಃ", "಼", "ಽ"
DIGITS = {chr(0x0CE6 + i): str(i) for i in range(10)}

# Anusvara (ಂ) is pronounced as the nasal of the following consonant's class.
_NASAL_BEFORE = {}
for group, nasal in (("ಕಖಗಘ", "n"), ("ಚಛಜಝ", "n"), ("ಟಠಡಢ", "ṇ"), ("ತಥದಧ", "n"), ("ಪಫಬಭ", "m")):
    for ch in group:
        _NASAL_BEFORE[ch] = nasal


def has_kannada(text: str) -> bool:
    return any("ಀ" <= ch <= "೿" for ch in text or "")


def transliterate(text: str, ascii_only: bool = False) -> str:
    text = unicodedata.normalize("NFC", text or "")
    out: list[str] = []
    i, n = 0, len(text)
    while i < n:
        ch = text[i]
        nxt = text[i + 1] if i + 1 < n else ""
        if ch in CONSONANTS:
            base = CONSONANTS[ch]
            if nxt == NUKTA:
                base = NUKTA_CONSONANTS.get(ch, base)
                i += 1
                nxt = text[i + 1] if i + 1 < n else ""
            if nxt == VIRAMA:
                out.append(base)
                i += 2
                continue
            if nxt in SIGNS:
                out.append(base + SIGNS[nxt])
                i += 2
                continue
            out.append(base + "a")  # inherent vowel; Kannada keeps it at word end too
        elif ch in VOWELS:
            out.append(VOWELS[ch])
        elif ch == ANUSVARA:
            out.append(_NASAL_BEFORE.get(nxt, "m"))
        elif ch == VISARGA:
            out.append("h")
        elif ch in DIGITS:
            out.append(DIGITS[ch])
        elif ch in (NUKTA, VIRAMA, AVAGRAHA, "‌", "‍"):
            pass  # stray marks / zero-width joiners
        else:
            out.append(ch)  # spaces, punctuation, Latin text pass through
        i += 1

    result = "".join(out)
    # Capitalize the start of each sentence so lines read like English.
    result = re.sub(r"(^|[.!?]\s+)([a-zāīūēōṭḍṇḷ])", lambda m: m.group(1) + m.group(2).upper(), result)
    if ascii_only:
        return "".join(c for c in unicodedata.normalize("NFD", result) if not unicodedata.combining(c))
    return result


# Macron / dot spelling -> doubled vowels and plain letters. Order matters only for the capitals.
_PLAIN = {"ā": "aa", "ī": "ii", "ū": "uu", "ē": "ee", "ō": "oo", "Ā": "Aa", "Ī": "Ii", "Ū": "Uu",
          "Ē": "Ee", "Ō": "Oo", "ṭ": "t", "ḍ": "d", "ṇ": "n", "ḷ": "l", "ḻ": "l", "Ṭ": "T", "Ḍ": "D",
          "Ṇ": "N", "Ḷ": "L", "ś": "sh", "ṣ": "sh", "Ś": "Sh", "Ṣ": "Sh", "ṛ": "r", "ṝ": "r",
          "ṃ": "m", "ṁ": "m", "ḥ": "h", "ñ": "ny", "ṅ": "ng", "ṉ": "n", "ṟ": "r"}
_PLAIN_RX = re.compile("|".join(map(re.escape, _PLAIN)))


def plain_roman(text: str) -> str:
    """'nānu chennāgiddīni' -> 'naanu chennaagiddiini'. Leaves other text (and Kannada script) alone."""
    text = _PLAIN_RX.sub(lambda m: _PLAIN[m.group(0)], unicodedata.normalize("NFC", text or ""))
    # Any other accented Latin letter: drop the mark, keep the letter.
    # Only Latin letters are touched: Kannada script must never be decomposed (ೀ = ಿ + ೕ in NFD).
    return "".join(_strip_latin(c) if "\u00c0" <= c <= "\u024f" or "\u1e00" <= c <= "\u1eff" else c for c in text)


def _strip_latin(c: str) -> str:
    return "".join(x for x in unicodedata.normalize("NFD", c) if not unicodedata.combining(x))


_KN_RUN = re.compile(r"[\u0C80-\u0CFF]+(?:[\s.,!?]*[\u0C80-\u0CFF]+)*[?!.]?")
_PAREN_AFTER = re.compile(r"\s*\(([^()]*)\)")
_COMMA_AFTER = re.compile(r"\s*,\s*([^(),]+?)\s*(?=\))")


def _sound(text: str) -> str:
    text = "".join(c for c in unicodedata.normalize("NFD", text or "") if not unicodedata.combining(c))
    text = re.sub(r"[^a-z]", "", text.lower()).replace("w", "v")
    return re.sub(r"(.)\1+", r"\1", text)


def _same_sound(a: str, b: str) -> bool:
    import difflib
    a, b = _sound(a), _sound(b)
    return bool(a and b) and (a == b or difflib.SequenceMatcher(None, a, b).ratio() >= 0.8)


def roman_view(text: str) -> str:
    """A line for a learner who reads no Kannada script: every Kannada run becomes English letters.
    "Say ನಾನು ಚೆನ್ನಾಗಿದ್ದೀನಿ (nānu chennāgiddīni), 'I am fine'." -> "Say nānu chennāgiddīni, 'I am fine'."
    A bracket right after the Kannada that only spells it again is dropped; one that adds a meaning
    ("ಇವರು (ivaru, this person)") keeps the meaning: "ivaru (this person)"."""
    text = text or ""
    out, at = [], 0
    for m in _KN_RUN.finditer(text):
        kn = m.group(0)
        roman = transliterate(kn)
        before = text[at:m.start()]
        if re.search(r"[^\s\"'(]", "".join(out) + before) and not re.search(r"[.!?\n]\s*[\"'(]?$", "".join(out) + before):
            roman = roman[:1].lower() + roman[1:]   # mid-sentence: no capital
        end = m.end()
        par = _PAREN_AFTER.match(text, end)
        comma = _COMMA_AFTER.match(text, end)
        tail = ""
        if par:
            inner = par.group(1)
            head, _, rest = inner.partition(",")
            if _same_sound(inner, roman):
                end = par.end()
            elif _same_sound(head, roman):
                tail = f" ({rest.strip()})" if rest.strip() else ""
                end = par.end()
        elif comma and _same_sound(comma.group(1), roman):
            end = comma.end()   # "(ಇವರು, ivaru)" -> "(ivaru)"
        out.append(before)
        out.append(roman + tail)
        at = end
    out.append(text[at:])
    return "".join(out)


def without_kannada(text: str, vocab: dict | None = None) -> str:
    """A line for the English voice with no Kannada in it at all, neither script nor romanized words:
    "Introduce family near you (ಇವರು, ivaru), say ಸರಿ (sari) when ready" ->
    "Introduce family near you, say when ready". vocab: {romanized: Kannada} of words to drop too
    (LessonSession.spoken_vocab), for romanized Kannada written without the script."""
    text = text or ""
    out, at = [], 0
    for m in _KN_RUN.finditer(text):
        kn = m.group(0)
        roman = transliterate(kn)
        end = m.end()
        par = _PAREN_AFTER.match(text, end)
        comma = _COMMA_AFTER.match(text, end)
        tail = ""
        if par:
            inner = par.group(1)
            head, _, rest = inner.partition(",")
            if _same_sound(inner, roman):
                end = par.end()
            elif _same_sound(head, roman):
                tail = f" ({rest.strip()})" if rest.strip() else ""
                end = par.end()
        elif comma and _same_sound(comma.group(1), roman):
            end = comma.end()
        out.append(text[at:m.start()])
        out.append(tail)
        at = end
    out.append(text[at:])
    text = plain_roman("".join(out))
    for word in sorted((vocab or {}), key=len, reverse=True):
        w = word.strip(" .,!?")
        if len(w) >= 3:
            text = re.sub(r"(?<![\w-])" + re.escape(w) + r"(?![\w-])", "", text, flags=re.I)
    text = re.sub(r"\(\s*[,;]?\s*\)", "", text)            # brackets left empty
    text = re.sub(r"\(\s*,\s*", "(", text)
    text = re.sub(r"\s+([,.;:!?)])", r"\1", text)
    text = re.sub(r"([,;:])(?:\s*[,;:])+", r"\1", text)      # ", ," -> ","
    text = re.sub(r"(^|[.!?]\s*)[,;:]\s*", r"\1", text)
    text = re.sub(r"[,;:]\s*([.!?])", r"\1", text)
    return re.sub(r"[ \t]{2,}", " ", text).strip()
