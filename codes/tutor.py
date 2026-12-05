"""LeLa lesson controller. The tutor persona is AuTut, who speaks Kannada and English.

Pure Python (no torch / FastAPI) so it can be unit-tested without a GPU.

Split of responsibilities:
  * The controller owns the lesson plan (lessons/<track>_<NN>_<topic>.json), the current step,
    attempt counts and the conversation history. It decides when to move on.
  * The LLM is the "agent" inside each step: it classifies the student's turn
    (answer / clarification question), judges it, and writes what AuTut says.
  * Guardrails in code keep a small LLM from derailing the lesson: a fuzzy
    match on the expected Kannada phrase can force "advance", attempts are
    capped, and a bad LLM reply falls back to a deterministic hint.

Lesson flow (see flow.py): every lesson runs as Concept Intro -> Guided Repetition ->
Micro-Roleplay -> Mastery Check, then a wrap-up. Each step carries its "phase"; AuTut announces
each new phase. The student can interrupt at any step, in English or Kannada, with a question:
AuTut answers it, then asks the current step again (the step and its attempt count are kept).
When the lesson ends AuTut asks: next lesson, repeat this lesson, or stop for now (END_CHOICES).
"""

from __future__ import annotations

import copy
import dataclasses
import difflib
import json
import os
import re
import unicodedata
from dataclasses import dataclass, field
from typing import Awaitable, Callable, Optional

from flow import (INTRO_LEAD_EN, INTRO_LEAD_KN, PHASE_LABELS, PHASE_START, READY_LINE_EN, READY_LINE_SPOKEN, key_phrase,
                  phase_of)

# Said in place of the key-phrase list at the start of a lesson (English voice only).
INTRO_SPOKEN_EN = "Today's key phrases are on your card. You will hear each one in Kannada next."
# LELA_INTRO_KANNADA=1 (default): after the English lesson start, AuTut says the intro in Kannada, and
# the card lights up each key phrase as it is said. 0: the lesson start is English only.
INTRO_KANNADA = os.getenv("LELA_INTRO_KANNADA", "1") == "1"
INTRO_SPOKEN_EN_NOW = "Today's key phrases are on your card. Listen to each one in Kannada now."
from translit import has_kannada, plain_roman, roman_view, transliterate, without_kannada

# LLM call signature: (messages) -> raw assistant text. Injected so tests can fake it.
LLMFn = Callable[[list[dict]], Awaitable[str]]
# English -> Kannada translator (e.g. Sarvam). Optional; without it the LLM's own Kannada is used.
TranslateFn = Callable[[str], Awaitable[str]]

ACTIONS = ("advance", "retry", "explain", "answer")
TUTOR = "AuTut"
HISTORY_TURNS = 12          # last N lines of dialogue sent to the LLM
FUZZY_PASS = 0.80           # similarity at which code forces "advance"
# Vetted praise AuTut speaks when the LLM's own Kannada isn't trusted (see llm_kannada below).
PRAISE = [("ಚೆನ್ನಾಗಿದೆ!", "Well done!"), ("ತುಂಬಾ ಒಳ್ಳೆಯದು!", "Very good!"), ("ಸರಿಯಾಗಿದೆ!", "That's right!")]

SYSTEM_PROMPT = """You are AuTut, a warm, patient tutor who speaks Kannada and English, in a spoken 1-on-1 Kannada lesson with a beginner whose first language is English.
The teacher leads: AuTut asks, the student answers. The lesson plan is fixed by the app; you handle ONE student turn at a time.

Each lesson has four parts: concept intro, guided repetition (the student repeats one phrase after AuTut), micro-roleplay (a short conversation) and mastery check (the student answers alone). You receive the current part as "phase".
You receive: the current lesson step (what AuTut just asked, the goal, an example answer), how many attempts the student has made, the recent conversation, and the student's latest turn. Speech recognition can be imperfect, so judge the intent, not the spelling. "Canada" in the student's English always means "Kannada" (the language).

Choose exactly one action:
- "advance": the turn is an acceptable answer to the current step (small grammar or pronunciation slips are fine; praise briefly).
- "retry": the student tried to answer the step but it is wrong, incomplete, or an English answer (e.g. "hello" or "I am fine" in English). Coach them: tell them exactly what to say, in Kannada with the English meaning.
- "explain": the student asked for help with THIS step, in English or in Kannada (e.g. "ಅರ್ಥ ಏನು?", "ಮತ್ತೊಮ್ಮೆ ಹೇಳಿ") (meaning of a word, to repeat, to slow down, "what should I say?"). Answer the question briefly in English, give the Kannada phrase they need.
- "answer": the student asked any other question or made a remark that is not an attempt at the step (e.g. "When is the next class?", "Are you a real person?", "How do I say water?"). Answer it.

For "answer": say_en is AuTut's actual answer in plain, simple English, one or two short sentences, with no Kannada script, no romanization and no digits (write numbers as words), so it translates cleanly. say_kn is the same answer in Kannada. Be truthful: AuTut is an AI tutor in this app; there is no fixed class timetable, the student can start the next lesson whenever they like by picking it from the lesson list. If you do not know something, say so kindly.

Write AuTut's reply in two parallel fields (the app adds the English-letter pronunciation itself):
- "say_kn": what AuTut says aloud. Kannada script ONLY (no Latin letters, no digits), at most two short sentences.
- "say_en": English shown on screen: a translation of say_kn, plus any explanation.
Do NOT ask the next lesson question yourself; the app asks it after "advance".

Reply with JSON only:
{"action": "advance|retry|explain", "say_kn": "...", "say_en": "...", "note": "<one-line assessment for the log>"}"""

ANSWER_PROMPT = """You are AuTut, a warm Kannada and English tutor (an AI tutor in a lesson app) talking to a beginner whose first language is English.
The student just asked a question or made a remark in English. Answer it as AuTut.
If the student says "Canada", they mean Kannada, the language: answer about Kannada, never about the country.
Facts: there is no fixed class timetable; the student can start the next lesson whenever they like by picking it from the lesson list. If you do not know something, say so kindly.
- "say_en": the answer in plain, simple English, one or two short sentences, no Kannada script, no romanization, no digits (write numbers as words).
- "say_kn": the same answer in Kannada script.
Reply with JSON only:
{"action": "answer", "say_kn": "...", "say_en": "...", "note": "..."}"""

# Plain-text prompt for answering a side question. A free-text answer is far more reliable from a
# 4-bit 8B model than one squeezed into the JSON schema (that produced empty or junk answers).
ANSWER_TEXT_PROMPT = """You are AuTut, a friendly Kannada and English tutor (an AI tutor inside a lesson app). The student asked you something in English.
Reply with the answer only: one or two short, simple English sentences. Do not use Kannada script, romanization, digits (write numbers as words), lists or quotes.
Answer general-knowledge questions directly and correctly.
"Canada" in the question is speech recognition mishearing "Kannada": the student means the Kannada language, never the country. For "What is X in Kannada?" give the Kannada word for X.
About classes: there is no fixed timetable. The student can start the next lesson whenever they like, for example tomorrow, by picking it from the lesson list."""

ANSWER_EXAMPLES = [
    ("When is the next class?", "There is no fixed timetable. You can start the next lesson whenever you like, even tomorrow."),
    ("What is the capital of Karnataka?", "The capital of Karnataka is Bengaluru."),
]


# Common English words: a real English reply has at least one of them. Garbled decoder output such
# as "� closures �:// �ın readcrigue. ant." has none, or has replacement characters / URL bits.
_EN_COMMON = set("""a an the is are am was were be been you your i me my we our it its this that there
here to of in on at for from with and or but not no yes can will would do does did have has what when
where who how why which so if as by please thank thanks hello hi sure okay well good great very let say
said means mean word kannada lesson next any time like just one two three""".split())


def is_garbled(text: str) -> bool:
    """True for model output that is not readable English (bad decoding, a derailed small model)."""
    t = (text or "").strip()
    if not t:
        return False
    if "\ufffd" in t or "://" in t or re.search(r"[<>{}\[\]|\\^~`]", t):
        return True
    letters = [c for c in t if c.isalpha()]
    if letters and sum(1 for c in letters if c.isascii()) / len(letters) < 0.9:
        return True   # stray non-English letters ("ın", Cyrillic, CJK ...); Kannada is checked elsewhere
    words = re.findall(r"[a-z']+", t.lower())
    return not words or not any(w.strip("'") in _EN_COMMON for w in words)


def clean_answer(text: str) -> str:
    """Tidy a free-text LLM answer: drop junk tokens and labels, keep at most two sentences.
    Returns "" when the output is garbled, so the caller falls back to a safe reply."""
    if is_garbled(re.sub(r"[ಀ-೿]+", "", text or "")):
        return ""
    text = re.sub(r"\s+", " ", (text or "").strip())
    text = re.sub(r"^(AuTut|LeLa|Answer|Teacher)\s*:\s*", "", text, flags=re.I).strip(" \"'")
    text = re.sub(r"\S*_\S*", "", text)            # tokens like "can_hostname"
    text = text.replace('"', "")
    text = re.sub(r"[ಀ-೿]+", "", text)            # no Kannada script in the English line
    text = re.sub(r"\s+([.,!?])", r"\1", re.sub(r"\s+", " ", text)).strip()
    sentences = re.findall(r"[^.!?]+[.!?]?", text)
    return " ".join(x.strip() for x in sentences[:2] if x.strip())[:240]


_QUESTION = re.compile(r"^\s*(what|when|where|who|whom|whose|why|how|which|is|are|am|was|were|do|does|did|can|could|will|would|shall|should|may|might|have|has|tell me|please tell)\b", re.I)


# English help requests that really are about the current step ("what does X mean?", "repeat please").
_HELP = re.compile(r"\b(say|said|mean|means|meaning|repeat|again|slow|slower|pronounce|spell|what should|answer|reply)\b", re.I)
# "How do you say X?" / "What is X in Kannada?" -> X, so AuTut can speak X in Kannada.
_HOW_SAY = [
    re.compile(r"how (?:do|would|can|should|to) (?:you |i |we )?say,?\s+['\"]?(.+?)['\"]?\s*(?:in kannada)?[?.!]*$", re.I),
    re.compile(r"what(?:'s| is) ['\"]?(.+?)['\"]? in kannada[?.!]*$", re.I),
    re.compile(r"(?:what(?:'s| is) )?the kannada (?:word|name) for ['\"]?(.+?)['\"]?[?.!]*$", re.I),
]

# Words a translator gives in one gender only ("student" came back as ವಿದ್ಯಾರ್ಥಿನಿ, a female
# student). AuTut teaches the common form and names the other one in the English.
WORD_FORMS = {
    "student": ("ವಿದ್ಯಾರ್ಥಿ", "a female student is ವಿದ್ಯಾರ್ಥಿನಿ"),
    "teacher": ("ಶಿಕ್ಷಕ", "a female teacher is ಶಿಕ್ಷಕಿ"),
}


# Romanized Kannada that is also an English word (or the language's own name): kept as English.
_EN_LOOKALIKE = set("""kannada lela a an i o e aha ada ola ele ante bale male mane tale tare kare karma bat kat
bord haus lain hode kone sale pale bale tone nine ide ate are pane mare cure dare hare
pen let get help stand park train metro kilo hum rum rash ding dang ado bay hay bins halo shale""".split())
# ^ the second line: English words that are also Kannada lesson words (mostly loans: ಪೆನ್, ಲೇಟ್, ಮೆಟ್ರೋ).
#   Left out, the English voice keeps them ("will you give me a pen?", "Let's"), not drops them.
_KN_WORDS_RUN = re.compile(r"[\u0C80-\u0CFF]+(?:[ ][\u0C80-\u0CFF]+)*")


def _fold(text: str) -> str:
    import unicodedata
    return "".join(c for c in unicodedata.normalize("NFKD", text) if not unicodedata.combining(c))


def _collect_kannada(obj, out: dict) -> None:
    """Every Kannada word and phrase in obj (a lesson, a string, ...) into out as {romanized: Kannada}."""
    if isinstance(obj, dict):
        for v in obj.values():
            _collect_kannada(v, out)
    elif isinstance(obj, list):
        for v in obj:
            _collect_kannada(v, out)
    elif isinstance(obj, str):
        for run in _KN_WORDS_RUN.findall(obj):
            for kn in {run, *run.split()}:
                roman = transliterate(kn).strip(" .,!?")
                # Diacritic spelling ("Ēnu"), its lower case, the doubled-vowel one ("Eenu", as the LLM
                # or older text may write it) and the folded one ("Enu").
                for key in (roman, _fold(roman), plain_roman(roman), _fold(plain_roman(roman)),
                            transliterate(kn, ascii_only=True).strip(" .,!?")):
                    if len(key) >= 3 and _fold(key).lower() not in _EN_LOOKALIKE:
                        out.setdefault(key, kn)


def english_word(text: str) -> str:
    """"How do you say a student in Kannada?" -> "student" ("" if it isn't that kind of question)."""
    word = phrase_to_say(text) or ""
    return re.sub(r"^(?:a|an|the)\s+", "", word.strip(" '\".,!?"), flags=re.I)


# Kannada interruptions asking for help with the current step: "what does it mean?", "say it again",
# "I didn't understand", "slowly", "how do I say it?". Only used when the turn is not a match.
_KN_HELP = re.compile(r"(ಅರ್ಥ|ಗೊತ್ತಾಗಲಿಲ್ಲ|ಗೊತ್ತಾಗ್ಲಿಲ್ಲ|ಗೊತ್ತಿಲ್ಲ|ತಿಳಿಯಲಿಲ್ಲ|ಮತ್ತೊಮ್ಮೆ|ಇನ್ನೊಮ್ಮೆ ಹೇಳಿ|ನಿಧಾನ|ಹೇಗೆ ಹೇಳ)")

# End of lesson: what the student wants next. Checked in this order ("ಮತ್ತೆ ಸಿಗೋಣ" is "see you", not "again").
END_CHOICES = ("next", "repeat", "stop")
_CHOICE_RX = [
    ("stop", re.compile(r"(ಸಾಕು|ನಿಲ್ಲಿಸ|ಮತ್ತೆ ಸಿಗೋಣ|ಮತ್ತೆ ಭೇಟಿಯಾಗೋಣ|ಹೋಗಿ ಬರ|ಬೇಡ|\b(stop|end|enough|quit|later|bye|goodbye|done for (now|today)|no more|finish)\b)", re.I)),
    ("repeat", re.compile(r"(ಮತ್ತೆ|ಮತ್ತೊಮ್ಮೆ|ಇನ್ನೊಮ್ಮೆ|ಪುನಃ|ಇದೇ ಪಾಠ|\b(repeat|again|redo|once more|same lesson|start over|this lesson)\b)", re.I)),
    ("next", re.compile(r"(ಮುಂದಿನ|ಮುಂದೆ|ಹೊಸ ಪಾಠ|\b(next|continue|move on|go on|new lesson)\b)", re.I)),
]
_ASKS_TO = re.compile(r"^\s*(can|could|shall|should|may|let's|let us|please|i want|i'd like|i would like)\b", re.I)
END_ASK = ("ಮುಂದಿನ ಪಾಠ ಶುರು ಮಾಡೋಣವೇ, ಈ ಪಾಠವನ್ನು ಮತ್ತೆ ಮಾಡೋಣವೇ, ಅಥವಾ ಈಗ ಸಾಕೇ?",
           "Shall we start the next lesson, repeat this lesson, or stop for now?")
END_ASK_LAST = ("ಈ ಪಾಠವನ್ನು ಮತ್ತೆ ಮಾಡೋಣವೇ, ಅಥವಾ ಈಗ ಸಾಕೇ?",
                "That was the last lesson. Shall we repeat this lesson, or stop for now?")
# A new learner's first lesson: AuTut introduces itself (English, then the same in Kannada).
_NUM_EN = "zero one two three four five six seven eight nine ten".split()
_NUM_KN = ["ಸೊನ್ನೆ", "ಒಂದು", "ಎರಡು", "ಮೂರು", "ನಾಲ್ಕು", "ಐದು", "ಆರು", "ಏಳು", "ಎಂಟು", "ಒಂಬತ್ತು", "ಹತ್ತು"]


def welcome_lines(n_lessons: int) -> tuple[str, str]:
    """(Kannada, English) of AuTut's self-introduction for a new learner."""
    n_en = _NUM_EN[n_lessons] if 0 < n_lessons < len(_NUM_EN) else str(n_lessons)
    n_kn = _NUM_KN[n_lessons] if 0 < n_lessons < len(_NUM_KN) else ""
    en = (f"Hello! My name is AuTut. I am your virtual Kannada teacher. We have {n_en} lessons, and each "
          "lesson has small parts. You can speak in English whenever you need to, but please keep trying "
          "in Kannada. That is the best way to learn. Let's begin!")
    kn = (f"ನಮಸ್ಕಾರ! ನನ್ನ ಹೆಸರು ಆಟುಟ್. ನಾನು ನಿಮ್ಮ ವರ್ಚುವಲ್ ಕನ್ನಡ ಶಿಕ್ಷಕ. ನಮ್ಮಲ್ಲಿ {n_kn} ಪಾಠಗಳಿವೆ, "
          "ಪ್ರತಿ ಪಾಠದಲ್ಲಿ ಸಣ್ಣ ಭಾಗಗಳಿವೆ. ಬೇಕಾದಾಗ ನೀವು ಇಂಗ್ಲಿಷಿನಲ್ಲಿ ಮಾತನಾಡಬಹುದು, ಆದರೆ ಕನ್ನಡದಲ್ಲೇ "
          "ಪ್ರಯತ್ನಿಸುತ್ತಿರಿ. ಕಲಿಯಲು ಅದೇ ಉತ್ತಮ ದಾರಿ. ಶುರು ಮಾಡೋಣ!")
    return re.sub(r"\s+", " ", kn), en


# What the student says decides: AuTut confirms the pick, and when it has finished speaking the
# page opens the next lesson, restarts this one, or goes back to the lesson list by itself.
END_REPLY = {
    "next": ("ಸರಿ! ಮುಂದಿನ ಪಾಠ ಶುರು ಮಾಡೋಣ.", "Great! Let's start the next lesson."),
    "repeat": ("ಸರಿ! ಈ ಪಾಠವನ್ನು ಮತ್ತೆ ಮಾಡೋಣ.", "Sure! Let's do this lesson again."),
    "stop": ("ಸರಿ, ಮತ್ತೆ ಸಿಗೋಣ!", "Okay, see you next time! Your progress is saved."),
}
# The reply wasn't one of the choices: say so, and ask again with what to say.
END_UNCLEAR = ("ಕ್ಷಮಿಸಿ, ನನಗೆ ಅರ್ಥವಾಗಲಿಲ್ಲ.", "Sorry, I didn't catch that.")
END_HOW = {"next": "ಮುಂದಿನ ಪಾಠ (mundina pāṭha) for the next lesson",
           "repeat": "ಮತ್ತೆ (matte) to repeat this lesson",
           "stop": "ಸಾಕು (sāku) to stop for now"}
RESUME = ("ಸರಿ, ನಾವು ನಿಲ್ಲಿಸಿದ ಕಡೆಯಿಂದ ಮುಂದುವರಿಸೋಣ.", "Let's go back to where we left off.")

# A pause in what AuTut says: app.py speaks the pieces as separate clips with a short silence between.
PAUSE = "\n"
# AuTut takes back an answer the student ended by mistake ("Redo my answer").
WELCOME_BACK_EN = "Welcome back! Let's continue where you left off."
REDO = ("ಸರಿ. ದಯವಿಟ್ಟು ಮತ್ತೊಮ್ಮೆ ಹೇಳಿ.", "Okay, that answer is taken back. Try again.")

# Practice after a question about a Kannada word ("How do you pronounce chennagiddini?"):
# AuTut says it, pauses, asks the student to say it, checks it, then goes back to the lesson.
PRACTICE_ASK = ("ಈಗ ನೀವು ಹೇಳಿ.", "Now you say it after me:")
PRACTICE_OK = ("ಚೆನ್ನಾಗಿದೆ!", "Well done!")
PRACTICE_AGAIN = ("ಇನ್ನೊಮ್ಮೆ ಪ್ರಯತ್ನಿಸಿ.", "Almost. Try once more:")
PRACTICE_SHOWN = ("ಪರವಾಗಿಲ್ಲ, ಅಭ್ಯಾಸ ಮಾಡುತ್ತಾ ಇರಿ.", "No problem, keep practising it.")
# A question about a Kannada word or phrase (pronunciation, meaning, how to say it).
# English speech recognition often hears "Kannada" as "Canada" ("What is a student in Canada?").
# In this app the student means the language, so the English transcript is corrected before
# anything else sees it (also for typed text). "Canadian" counts only where the language is meant.
_CANADA = re.compile(
    r"\b(?:canada|kanada|kannad|kannadda|kanadda|canara|kanara|kenneda|canadda)\b"
    r"|(?<=\bin )canadian\b|\bcanadian(?= (?:word|words|language|for|name)\b)", re.I)


def fix_kannada(text: str) -> str:
    """"What is a student in Canada?" -> "What is a student in Kannada?" (English text only)."""
    return _CANADA.sub("Kannada", text or "")


_LANG_Q = re.compile(r"\b(pronounc\w*|say|said|saying|spell\w*|mean|means|meaning|word|phrase|kannada)\b", re.I)
# English acknowledgements ("Okay", "Got it"): not an answer to grade, just a nudge to answer the step.
_ACK = re.compile(r"^\s*(ok|okay|okey|k|alright|all right|sure|fine|got it|i see|understood|hmm+|right|cool|great|nice)[\s.!]*$", re.I)
_SKIP = re.compile(r"\b(skip|later|no|not now|continue|move on|go on|next)\b", re.I)
PRACTICE_PASS = 0.75     # similarity for the practice phrase (ASR on a single new word is noisy)


# The same choices by sound (see _sound_key: marks, long vowels and double letters folded), so
# speech recognition variants pass: "ಈಗ ಸಾಕೆ" / "Iga sake" (enough for now), "ಮತ್ತ", "mundina".
_CHOICE_SOUNDS = [
    ("stop", {"saku", "sake", "saka", "saki", "sakai", "nilisi", "nilisu", "nilisona", "beda", "bedai",
              "bye", "bai", "stop", "stap", "enough", "quit", "later", "goodbye", "finish", "end", "done"}),
    ("repeat", {"mate", "mata", "matomme", "matome", "inome", "inomme", "punah", "punaha", "puna",
                "repeat", "ripit", "again", "agen", "redo"}),
    ("next", {"mundina", "mundinadu", "munde", "mundake", "next", "nekst", "hosa", "continue"}),
]
_STOP_PHRASES = ("matesigo", "matebetiyago", "hogibar")   # "see you again", "I'll go and come back"


def end_choice(text: str, lang: str) -> Optional[str]:
    """"next" / "repeat" / "stop" from the student's reply at the end of a lesson, or None."""
    text = (text or "").strip()
    if not text or (lang == "en" and looks_like_question(text) and not _ASKS_TO.match(text)):
        return None  # "When is the next class?" is a question, not a choice
    for choice, rx in _CHOICE_RX:
        if rx.search(text):
            return choice
    keys = [_sound_key(w) for w in re.split(r"[\s.,!?।]+", text) if w]
    if any(p in "".join(keys) for p in _STOP_PHRASES):
        return "stop"
    for choice, sounds in _CHOICE_SOUNDS:
        if any(k in sounds for k in keys):
            return choice
    return None


def _roman_key(text: str) -> str:
    """Letters only, lower case, in English letters: 'ಚೆನ್ನಾಗಿದ್ದೀನಿ' and 'Chenna gidini' become comparable."""
    if has_kannada(text):
        text = transliterate(text, ascii_only=True)
    return re.sub(r"[^a-z]", "", unicodedata.normalize("NFKD", text).lower())


def roman_similarity(said: str, phrase_kn: str) -> float:
    """0..1: how close the student's words (any script) are to a Kannada phrase, by sound."""
    s, p = _roman_key(said), _roman_key(phrase_kn)
    if not s or not p:
        return 0.0
    windows = [s[i : i + len(p)] for i in range(max(1, len(s) - len(p) + 1))]
    return max(difflib.SequenceMatcher(None, w, p).ratio() for w in windows)


def lesson_phrase_in(text: str, lesson: dict) -> Optional[str]:
    """The lesson's Kannada phrase or word the student is asking about, written in English letters
    ("How do you pronounce chenna gidinai?" -> "ಚೆನ್ನಾಗಿದ್ದೀನಿ"), or None. Uses only the lesson's
    own hand-checked Kannada, never the LLM's."""
    from flow import key_phrase  # local: flow imports nothing from here, but keep the module light

    cands = set()
    for st in lesson["steps"]:
        phrases = list(st.get("expected_kn") or [])
        kp = key_phrase(st)
        if kp:
            phrases.append(kp[0])
        for ph in phrases:
            ph = kannada_only(ph).strip(" .,!?")
            if ph:
                cands.add(ph)
                cands.update(w.strip(" .,!?") for w in ph.split())
    text = re.sub(r"\bkannada\b", " ", text, flags=re.I)  # "kannada" itself sounds like ಕನ್ನ...
    best, best_key = None, (0.0, 0)
    for c in cands:
        n = len(_roman_key(c))
        if n < 5:                        # too short to tell apart from English words
            continue
        key = (round(roman_similarity(text, c), 2), len(c))
        if key[0] >= (0.8 if n >= 8 else 0.9) and key > best_key:
            best, best_key = c, key
    return best


def phrase_to_say(text: str) -> Optional[str]:
    for rx in _HOW_SAY:
        m = rx.search(text or "")
        if m and m.group(1).strip():
            return m.group(1).strip()
    return None


# "What is X?" / "What does X mean?" about a Kannada word the student heard (e.g. ಸಿದ್ಧವೇ in the
# intro's "ಸಿದ್ಧವೇ?"). AuTut explains the word and asks the step again; it is not a help request
# for the step ("Sure, slowly" + the whole step again), which is what "mean" used to trigger.
_MEANS_EN = [
    re.compile(r"^\s*(?:and |so |sorry,? |sir,? |okay,? |ok,? )?what (?:does|do|did) ['\"]?(.+?)['\"]? (?:mean|means|stand for)\b.*$", re.I),
    re.compile(r"^.*?\b(?:what is|what's|whats|tell me) the meaning of ['\"]?(.+?)['\"]?\s*[?.!]*$", re.I),
    re.compile(r"^.*?\bmeaning of ['\"]?(.+?)['\"]?\s*[?.!]*$", re.I),
    re.compile(r"^\s*what is meant by ['\"]?(.+?)['\"]?\s*[?.!]*$", re.I),
    re.compile(r"^\s*(?!(?:what|whats|what's|tell|and|so|the)\b)['\"]?(.+?)['\"]?,? (?:means|meaning) what\s*[?.!]*$", re.I),
    re.compile(r"^\s*(?!(?:what|whats|what's|tell|and|so|the)\b)['\"]?(.+?)['\"]? meaning\s*[?.!]*$", re.I),
]
# "What is X?" counts only when X turns out to be a Kannada word (else it is an ordinary question).
_WHAT_IS_EN = re.compile(r"^\s*(?:and |so |sorry,? |okay,? |ok,? )?(?:what is|what's|whats|what are) ['\"]?(.+?)['\"]?\s*[?.!]*$", re.I)
# Kannada: "ಸಿದ್ಧವೇ ಅಂದರೆ ಏನು?", "ಸಿದ್ಧವೇ ಅಂದ್ರೆ?", "ಸಿದ್ಧವೇ ಅರ್ಥ ಏನು?", "ಸಿದ್ಧವೇ ಎಂದರೆ ಏನು?"
_MEANS_KN = re.compile(r"^\s*(.+?)\s*(?:ಅಂದರೆ|ಅಂದ್ರೆ|ಎಂದರೆ|ಅಂದ್ರ|ಅಂದರ|ಇದರ ಅರ್ಥ|ಅದರ ಅರ್ಥ|ಪದದ ಅರ್ಥ|ಅರ್ಥ)(?:\s|$|[?.!])")
# Words that point at the step itself ("what does it mean?"): that is a help request, not a word.
_NOT_A_WORD = re.compile(r"^(?:it|this|that|these|those|they|them|he|she|you|that word|this word|"
                         r"the meaning|meaning|the word|this phrase|that phrase|the phrase|the sentence|this sentence|"
                         r"ಇದು|ಅದು|ಇದರ|ಅದರ|ಇದಕ್ಕೆ|ಅದಕ್ಕೆ)$", re.I)
_QUOTE_STRIP = " '\"‘’“”.,!?;:"


def word_meaning_asked(text: str, lang: str) -> tuple[Optional[str], bool]:
    """(X, sure) for a question about what a word means: "what is 'Siddave'?" -> ("Siddave", False),
    "what does siddave mean?" -> ("siddave", True), "ಸಿದ್ಧವೇ ಅಂದರೆ ಏನು?" -> ("ಸಿದ್ಧವೇ", True).
    sure=False: only a "what is X?", which is about a word only if X is a Kannada word AuTut knows.
    (None, False) for anything else, including "what does it mean?" and "what is X in Kannada?"."""
    text = (text or "").strip()
    if not text or phrase_to_say(text):
        return None, False
    found, sure = None, False
    if has_kannada(text):
        m = _MEANS_KN.match(text)
        if m:
            found, sure = m.group(1), True
    if not found:
        for rx in _MEANS_EN:
            m = rx.match(text)
            if m:
                found, sure = m.group(1), True
                break
    if not found:
        m = _WHAT_IS_EN.match(text)
        if m:
            found = m.group(1)
    if not found:
        return None, False
    word = re.sub(r"^(?:the (?:kannada )?word|the phrase|the kannada|this word|word)\s+", "", found.strip(_QUOTE_STRIP), flags=re.I)
    word = word.strip(_QUOTE_STRIP)
    if not word or _NOT_A_WORD.match(word) or len(word.split()) > 6:
        return None, False
    return word, sure


# AuTut's own Kannada (in its prompts and replies, not in the lesson JSON), with what it means:
# English, and a simpler Kannada way to say it (or "").
AUTUT_WORDS = {
    "ಸಿದ್ಧವೇ": ("are you ready?", "ತಯಾರಾಗಿದ್ದೀರಾ?",
               "ಸಿದ್ಧ (siddha) means 'ready', and ವೇ (vē) at the end makes it a question."),
    "ಸಿದ್ಧ": ("ready", "ತಯಾರು", ""),
    "ಸರಿ": ("okay, right", "ಆಯ್ತು", ""),
    "ನಮಸ್ಕಾರ": ("hello (a respectful greeting)", "", ""),
    "ಶುರು ಮಾಡೋಣ": ("let's begin", "", ""),
    "ಚೆನ್ನಾಗಿದೆ": ("well done, it's good", "", ""),
    "ಮತ್ತೊಮ್ಮೆ": ("once more, again", "", ""),
    "ಇನ್ನೊಮ್ಮೆ ಪ್ರಯತ್ನಿಸಿ": ("try once more", "", ""),
    "ಈಗ ನೀವು ಹೇಳಿ": ("now you say it", "", ""),
    "ಪರವಾಗಿಲ್ಲ": ("no problem, that's okay", "", ""),
    "ಮುಖ್ಯ ಮಾತುಗಳು": ("key phrases", "", ""),
    "ಇವತ್ತಿನ ಪಾಠದ ಮುಖ್ಯ ಮಾತುಗಳು": ("today's key phrases", "", ""),
    "ಪಾಠ": ("lesson", "", ""),
    "ಹೇಳಿ": ("say (it), please", "", ""),
    "ಕೇಳಿ": ("ask, please (also: listen)", "", ""),
    "ನಿಧಾನವಾಗಿ": ("slowly", "", ""),
}
WORD_PASS = 0.80   # how close (by sound) the student's word must be to a Kannada word AuTut knows


def _sound_sim(a: str, b: str) -> float:
    """Whole-text similarity by sound (any script): "Siddave" vs ಸಿದ್ಧವೇ."""
    ka, kb = _sound_key(a), _sound_key(b)
    if not ka or not kb:
        return 0.0
    return difflib.SequenceMatcher(None, ka, kb).ratio()


_KN_QUESTION = re.compile(r"(\?|ಏನು|ಯಾರು|ಎಲ್ಲಿ|ಯಾವಾಗ|ಹೇಗೆ|ಯಾಕೆ|ಏಕೆ|ಎಷ್ಟು|ಯಾವ|ಹೇಳ್ತೀರಾ|ಹೇಳುತ್ತೀರಾ)")


def looks_like_kn_question(text: str) -> bool:
    return bool(text) and bool(_KN_QUESTION.search(text))


def looks_like_question(text: str) -> bool:
    return bool(text) and (text.rstrip().endswith("?") or bool(_QUESTION.match(text)))


RESPONSE_SCHEMA = {
    "type": "object",
    "properties": {
        "action": {"type": "string", "enum": list(ACTIONS)},
        "say_kn": {"type": "string"},
        "say_en": {"type": "string"},
        "note": {"type": "string"},
    },
    "required": ["action", "say_kn", "say_en"],
}


# ---------------------------------------------------------------- text helpers

_KN_KEEP = re.compile(r"[^ಀ-೿\s.,!?]")
_PUNCT = re.compile(r"[\s.,!?।'\"-]+")


def kannada_only(text: str) -> str:
    """Strip anything the Kannada TTS should not read (Latin, digits, markup)."""
    text = unicodedata.normalize("NFC", text or "")
    text = re.sub(r"\s+", " ", _KN_KEEP.sub(" ", text))
    return re.sub(r"\s+([.,!?])", r"\1", text).strip()


def _norm(text: str) -> str:
    return _PUNCT.sub("", unicodedata.normalize("NFC", text or ""))


WORD_OK = 0.75   # a word of the expected phrase counts as said at this similarity
WORD_JOINED = 0.90  # two expected words said as one ("ನನ್ನಮಗ"): strict, so "ನನ್ನ" alone is not "ನನ್ನ ಮಗ"


def _words(text: str) -> list[str]:
    return [w for w in (_norm(x) for x in unicodedata.normalize("NFC", text or "").split()) if w]


def _sound_key(word: str, glide: bool = True) -> str:
    """A word by sound with the fine marks folded away: n/n, l/l, t/t, d/d, long/short vowels,
    aspirates (dh/d) and doubled letters. Speech recognition (and learners) often miss these:
    ಅನ್ನ for ಅಣ್ಣ ("anna" for "anna") must still count, while ಮಗಳು stays different from ಮಗ."""
    key = re.sub(r"([bcdgjkpt])h", r"\1", _roman_key(word))
    # A word-initial "ya"/"ye" glide: speech recognition often hears ಯಾವ (yāva) as ಏವ (ēva), and
    # ಯಾಕೆ / ಏಕೆ are the same word. "ya", "ye" and "e" at the start of a word count as one sound.
    if glide:
        key = re.sub(r"^(?:y[ae]|e)+", "e", key)
    return re.sub(r"(.)\1+", r"\1", key)


def _word_sim(a: str, b: str) -> float:
    """Similarity of two whole words: Kannada letter by letter, else by sound in English letters.
    Words that sound the same once the fine marks are folded away count as the same word."""
    ka, kb = _sound_key(a), _sound_key(b)
    if ka and ka == kb:
        return 1.0
    if not (has_kannada(a) and has_kannada(b)):
        a, b = _roman_key(a), _roman_key(b)
    return difflib.SequenceMatcher(None, a, b).ratio() if a and b else 0.0


def word_check(student: str, expected_phrase: str, mode: str = "contains") -> tuple[float, list[tuple[str, str]]]:
    """Whole-word check of the student's reply against one expected phrase.

    Every word of the phrase must be said as a whole word: "ನನ್ನ ಮಗಳು" (my daughter) does NOT
    contain "ನನ್ನ ಮಗ" (my son), although the letters do. Extra words are fine
    ("ನಮಸ್ಕಾರ, ನಾನು ಚೆನ್ನಾಗಿದ್ದೀನಿ" contains "ನಾನು ಚೆನ್ನಾಗಿದ್ದೀನಿ"). mode "prefix" compares
    only the start of the reply. Returns (score 0..1, [(expected word, closest word said)] for the
    words that were not said)."""
    said, want = _words(student), _words(expected_phrase)
    if not said or not want:
        return 0.0, []
    if mode == "prefix":
        said = said[: len(want) + 1]
    # Candidates: each word, and pairs of neighbours (speech recognition splits words: "ಚೆನ್ನಾಗಿ ದ್ದೀನಿ").
    cands = said + [a + b for a, b in zip(said, said[1:])]
    sims, close = [], []
    for w in want:
        best = max(cands, key=lambda c: _word_sim(w, c))
        sims.append(_word_sim(w, best))
        close.append(best)
    # ... and the other way round: two expected words run together into one ("ನನ್ನಮಗ").
    for i in range(len(want) - 1):
        joined = want[i] + want[i + 1]
        best = max(said, key=lambda c: _word_sim(joined, c))
        sim = _word_sim(joined, best)
        if sim >= WORD_JOINED and sim > min(sims[i], sims[i + 1]):
            sims[i], sims[i + 1] = max(sims[i], sim), max(sims[i + 1], sim)
    missing = [(w, c) for w, c, x in zip(want, close, sims) if x < WORD_OK]
    score = min(sims) if missing else sum(sims) / len(sims)
    return score, missing


def match_score(student: str, expected: list[str], mode: str) -> float:
    """0..1 similarity of the student's Kannada to the closest expected phrase (whole words)."""
    if not expected or mode == "llm":
        return 0.0
    return max((word_check(student, exp, mode)[0] for exp in expected), default=0.0)


def wrong_word(student: str, expected: list[str], mode: str) -> Optional[tuple[str, str]]:
    """(expected word, word said) when the student built one of the expected sentences but got a
    key word wrong (e.g. "ಆ ಹುಡುಗ ನನ್ನ ಮಗಳು" for "ಆ ಹುಡುಗ ನನ್ನ ಮಗ"): most of the phrase is
    clearly there, one word is not. None when the reply matches or is something else entirely."""
    if mode == "llm":
        return None
    best = None
    for exp in expected or []:
        score, missing = word_check(student, exp, mode)
        n = len(_words(exp))
        if not missing:
            return None  # this phrase was said
        if n >= 2 and n - len(missing) >= max(1, n / 2):
            if best is None or score > best[0]:
                best = (score, missing[0])
    return best[1] if best else None


def open_words(step: dict) -> set[str]:
    """The step's "open_words": words of its example answer that only stand for the learner's own
    choice (the place in "ನಿನ್ನೆ ನಾನು ಅಂಗಡಿಗೆ ಹೋಗಿದ್ದೆ" for "Where did you go yesterday?"). Any
    word, or none, may stand there: they are never graded and never called the wrong word."""
    return {w for x in step.get("open_words") or [] for w in _words(x)}


def graded_phrases(step: dict) -> list[str]:
    """The step's expected phrases with its open words taken out: what is actually graded
    ("ನಿನ್ನೆ ನಾನು ಹೋಗಿದ್ದೆ" for "ನಿನ್ನೆ ನಾನು ಅಂಗಡಿಗೆ ಹೋಗಿದ್ದೆ" when ಅಂಗಡಿಗೆ is open)."""
    free = open_words(step)
    out = []
    for exp in step.get("expected_kn") or []:
        if free:
            kept = [w for w in _words(exp) if w not in free]
            exp = " ".join(kept) if len(kept) < len(_words(exp)) else exp
        if exp and exp not in out:
            out.append(exp)
    return out


_DATIVE_END = ("ಗೆ", "ಕೆ", "ಕ್ಕೆ", "ಗೇ")


def dative_of(word: str) -> str:
    """'to <word>' in Kannada: ಊರು -> ಊರಿಗೆ, ಮನೆ -> ಮನೆಗೆ, ದೇವಸ್ಥಾನ -> ದೇವಸ್ಥಾನಕ್ಕೆ, ಆಫೀಸ್ -> ಆಫೀಸಿಗೆ."""
    if word.endswith(("ು", "ೂ", "್")):
        return word[:-1] + "ಿಗೆ"
    if "\u0C95" <= word[-1] <= "\u0CB9":   # a consonant with its inherent a
        return word + "ಕ್ಕೆ"
    return word + "ಗೆ"


def dative_slip(student: str, step: dict) -> Optional[tuple[str, str]]:
    """(word said, its 'to' form) when the step's open slot is a 'to <place>' (its example word
    ends in ಗೆ/ಕ್ಕೆ) and the student named their own place without the ending: "ನಿನ್ನೆ ನಾನು ಊರು
    ಹೋಗಿದ್ದೆ" -> ("ಊರು", "ಊರಿಗೆ"). The answer still passes; this is only a gentle correction."""
    free = open_words(step)
    if not free:
        return None
    said = _words(student)
    for exp in step.get("expected_kn") or []:
        want = _words(exp)
        for i, w in enumerate(want[:-1]):
            if w not in free or not w.endswith(_DATIVE_END):
                continue
            # The word after the slot (the verb), or any one-word answer the step accepts (ಹೋದೆ).
            anchors = [want[i + 1]] + [p for p in graded_phrases(step) if len(_words(p)) == 1]
            hit = lambda k: max(_word_sim(a, said[k]) for a in anchors)
            j = max(range(len(said)), key=hit, default=-1)
            if j < 1 or hit(j) < WORD_OK:
                continue
            cand = said[j - 1]
            fixed = [x for x in want if x not in free]
            if (not has_kannada(cand) or cand.endswith(_DATIVE_END) or cand.endswith("ಲು")
                    or any(_word_sim(x, cand) >= WORD_OK for x in fixed)):
                continue
            return cand, dative_of(cand)
    return None


NEAR_JOINED = 0.80   # a said word this close to two model words joined is a run-together near-miss
_KN_PHRASE = re.compile(r"[ಀ-೿]+(?:[ \t]+[ಀ-೿]+)*\??")


def model_phrases(step: dict) -> list[str]:
    """The full Kannada sentences a step models, longest first: the step's "model_kn" if set, else
    the Kannada runs in its hints that contain one of the expected phrases ("ನಿಮ್ಮ ಮನೆ ಎಲ್ಲಿದೆ?"
    for expected "ನಿಮ್ಮ ಮನೆ")."""
    if step.get("model_kn"):
        return [step["model_kn"]] if isinstance(step["model_kn"], str) else list(step["model_kn"])
    out = []
    for text in (step.get("hint_en", ""), step.get("hint_kn", "")):
        for run in _KN_PHRASE.findall(unicodedata.normalize("NFC", text or "")):
            if len(_words(run)) >= 2 and run not in out and any(
                    not word_check(run, exp)[1] for exp in step.get("expected_kn") or []):
                out.append(run)
    return sorted(out, key=lambda r: -len(_words(r)))


def _split_joined(said: str, a: str, b: str) -> Optional[str]:
    """The part of `said` that stands for b, when `said` is a followed by (something like) b."""
    if has_kannada(said) and has_kannada(a) and said.startswith(a) and len(said) > len(a):
        rest = said[len(a):]
    else:
        ks, ka = _roman_key(said), _roman_key(a)
        if not (ka and ks.startswith(ka) and len(ks) > len(ka)):
            return None
        rest = ks[len(ka):]
    return rest if _word_sim(b, rest) >= WORD_OK else None


def run_together(student: str, step: dict) -> Optional[dict]:
    """A near-miss: the student said the step's model sentence, but ran two of its words together
    into one ("ನಿಮ್ಮ ಮನೆಯಲ್ಲಿದೆ", nimma maneyallide, for "ನಿಮ್ಮ ಮನೆ ಎಲ್ಲಿದೆ", nimma mane ellide).
    That is right, with a pronunciation slip, not a wrong word. "ನನ್ನಮಗಳು" for "ನನ್ನ ಮಗ" is not
    one: ಮಗಳು (daughter) is not ಮಗ (son). Returns {"model", "a", "b", "said", "rest"} or None."""
    said, free = _words(student), open_words(step)
    for model in model_phrases(step):
        want = _words(model)
        for i in range(len(want) - 1):
            a, b = want[i], want[i + 1]
            for j, c in enumerate(said):
                if _word_sim(a + b, c) < NEAR_JOINED or _word_sim(a, c) >= WORD_OK:
                    continue
                rest = _split_joined(c, a, b)
                if rest is None:
                    continue
                others = said[:j] + said[j + 1:]
                if all(others and max(_word_sim(w, o) for o in others) >= WORD_OK
                       for k, w in enumerate(want) if k not in (i, i + 1) and w not in free):
                    return {"model": model, "a": a, "b": b, "said": c, "rest": rest}
    return None


def near_miss_lines(student: str, near: dict) -> tuple[str, str]:
    """(Kannada, English) feedback for a run-together near-miss: how to say it right."""
    a, b, model = near["a"], near["b"], near["model"]
    ra, rb, rm = (transliterate(x).lower() for x in (a, b, model))
    rest = near["rest"]
    r_rest = (transliterate(rest) if has_kannada(rest) else rest).lower()
    heard = (transliterate(student) if has_kannada(student) else student).strip(" .?!")
    en = f'Almost right! I heard "{heard}": you ran {a} ({ra}) and {b} ({rb}) together into one word'
    if _sound_key(rest, glide=False) != _sound_key(b, glide=False):   # "yallide" for "ellide": worth saying
        en += f', so {rb} came out as "{r_rest}"'
    en += (f". Say them as two words, with a small break: {a} ({ra}) ... {b} ({rb}). "
           f"The whole sentence is {model} ({rm}).")
    end = "?" if model.endswith("?") else "."
    kn = f"ಬಹುತೇಕ ಸರಿ! ಇವು ಎರಡು ಪದಗಳು.{PAUSE}{a}.{PAUSE}{b}.{PAUSE}{model.rstrip('?')}{end}"
    return kn, en


def parse_llm_json(raw: str) -> Optional[dict]:
    """Pull the first JSON object out of the model output and validate it."""
    if not raw:
        return None
    start, end = raw.find("{"), raw.rfind("}")
    if start < 0 or end <= start:
        return None
    try:
        data = json.loads(raw[start : end + 1])
    except json.JSONDecodeError:
        return None
    if data.get("action") not in ACTIONS:
        return None
    data["say_kn"] = kannada_only(data.get("say_kn", ""))
    data["say_en"] = str(data.get("say_en", "")).strip()
    if is_garbled(re.sub(r"[ಀ-೿]+", "", data["say_en"])):
        print(f"[LLM] garbled say_en dropped: {data['say_en']!r}")
        data["say_en"] = ""
    return data


def student_display(text: Optional[str], lang: str) -> Optional[str]:
    """What the student sees under "You said": English letters for Kannada, English as is."""
    if not text:
        return text
    return transliterate(text) if lang == "kn" or has_kannada(text) else text


# ---------------------------------------------------------------- data types

@dataclass
class TutorTurn:
    """One thing AuTut says: shown on screen and (Kannada part) spoken."""
    kn: str
    roman: str
    en: str
    state: str
    action: str = "prompt"
    passed: Optional[bool] = None
    student: Optional[str] = None
    student_lang: str = "kn"
    lesson_done: bool = False
    phase: str = ""
    choices: Optional[list] = None      # set at the end of a lesson: what the student can pick
    choice: Optional[str] = None        # the student's pick ("next" / "repeat" / "stop")
    mastery: Optional[dict] = None      # {"right": k, "total": n} once the lesson is done
    focus: Optional[dict] = None        # the phrase card on screen (LessonSession.annotate)
    position: Optional[dict] = None     # {"phase", "i", "n"}: step i of n in this phase
    score: Optional[float] = None       # how close the student's Kannada was (0..1), when graded
    speak_en: Optional[str] = None      # English AuTut also SAYS after the Kannada (lesson start), else None
    speak_en_kn: Optional[dict] = None  # {romanized: Kannada} in speak_en, said by the Kannada voice instead
    # What AuTut says, in order: [("en" | "kn", text), ...], with a pause between parts. None: the
    # Kannada (kn) and then speak_en, if set. Used for "English first, then Kannada".
    speech: Optional[list] = None

    def to_json(self) -> dict:
        return {
            "type": "tutor",
            "teacher_kannada": self.kn,
            "romanized": self.roman,
            "english_help": self.en,
            # The same in English letters only (no Kannada script), for the transliteration-only screen.
            "english_help_roman": roman_view(self.en),
            "state": self.state,
            "action": self.action,
            "passed": self.passed,
            "student_transcript": self.student,
            "student_display": student_display(self.student, self.student_lang),
            "lesson_done": self.lesson_done,
            "phase": self.phase,
            "phase_label": PHASE_LABELS.get(self.phase, ""),
            "choices": self.choices,
            "choice": self.choice,
            "mastery": self.mastery,
            "focus": self.focus,
            "position": self.position,
            "score": None if self.score is None else round(self.score, 2),
        }


def _spoken_as_shown(turn: TutorTurn, say_en: str) -> TutorTurn:
    """AuTut SAYS the English it shows (say_en, the first part of the chat text), then the Kannada:
    the chat and the voice tell the student the same thing."""
    if say_en and not turn.speech:
        turn.speech = [("en", say_en)] + ([("kn", turn.kn)] if kannada_only(turn.kn) else [])
    return turn


ERROR_TAGS = ("wrong_word", "run_together", "close", "off_target", "answered_in_english")


@dataclass
class LessonSession:
    lesson: dict
    llm: LLMFn
    step_idx: int = 0
    attempts: int = 0
    history: list[str] = field(default_factory=list)
    done: bool = False
    # False: AuTut only SPEAKS hand-checked Kannada (lesson lines, hints, praise); the LLM still
    # judges each turn and writes the English explanations. An 8B model's Kannada is often
    # ungrammatical, which IndicF5 then reads out as garble. Turn on with a stronger model.
    llm_kannada: bool = False
    turns: int = 0
    # English questions are answered in Kannada: the LLM writes the answer in English and this
    # translates it (much better Kannada than Llama 8B writes). None: use the LLM's own Kannada.
    translate: Optional[TranslateFn] = None
    # Plain-text LLM call (no JSON schema) used to answer side questions. None: use llm + JSON.
    chat: Optional[LLMFn] = None
    # When the student answers in English: "repeat" (default) = AuTut says it in Kannada and asks
    # the student to say it in Kannada before moving on; "accept" = says it in Kannada and moves on.
    english_answers: str = "repeat"
    # How each step was passed in this run, for the progress card: "first_try" (no retries),
    # "passed" (after coaching, or answered in English) or "shown" (out of attempts, AuTut modeled it).
    results: dict = field(default_factory=dict)
    # Set by the app: is there a lesson after this one? (changes the end-of-lesson question)
    has_next: bool = True
    # The student's end-of-lesson pick, once made ("next" / "repeat" / "stop").
    choice: Optional[str] = None
    _vocab: Optional[dict] = field(default=None, repr=False)   # see spoken_vocab()
    # A side practice in progress: {"kn": phrase, "tries": n}. The lesson step is kept meanwhile.
    practice: Optional[dict] = None
    # Similarity of the student's last graded Kannada answer (match_score / roman_similarity).
    last_score: Optional[float] = None
    # The Assessor's error tags for this run, one per missed attempt, saved on the progress card:
    # {"step", "phase", "tag", "said", "expected"}. Tags (ERROR_TAGS): "wrong_word" (a key word
    # swapped, ಮಗಳು for ಮಗ), "run_together" (two words said as one), "close" (small slips),
    # "off_target" (a different answer), "answered_in_english".
    errors: list = field(default_factory=list)

    @property
    def step(self) -> dict:
        return self.lesson["steps"][self.step_idx]

    def _log(self, who: str, text: str) -> None:
        self.history.append(f"{who}: {text}")
        del self.history[:-HISTORY_TURNS]

    @property
    def phase(self) -> str:
        return "end" if self.done else phase_of(self.step)

    def _phase_start(self) -> Optional[tuple[str, str]]:
        """AuTut's line when the current step opens a new part of the lesson, else None."""
        if self.step_idx == 0 or "phase" not in self.step:
            return None
        prev = phase_of(self.lesson["steps"][self.step_idx - 1])
        if prev == self.phase or (self.phase == "close" and prev not in ("mastery", "review")):
            return None
        return PHASE_START.get(self.phase)

    def _prompt_turn(self, prefix: Optional[TutorTurn] = None, reprompt: bool = False,
                     announce: bool = False) -> TutorTurn:
        """AuTut asks the current step's question, optionally after praise/feedback.

        reprompt: after answering a side question, use the step's shorter "reprompt_kn" if it has
        one (the goodbye step would otherwise repeat its whole closing speech), after a short
        "back to the lesson" line. announce: the step was just reached, so name a new phase."""
        st = self.step
        kn, en = st["tutor_kn"], st["tutor_en"]
        if reprompt and "reprompt_kn" in st:
            kn, en = st["reprompt_kn"], st.get("reprompt_en", "")
        if reprompt and kn:
            kn, en = f"{RESUME[0]}{PAUSE}{kn}", f"{RESUME[1]}\n{en}"
        start = self._phase_start() if announce else None
        if start:
            kn, en = f"{start[0]} {kn}", f"{start[1]}\n{en}"
        turn = TutorTurn(kn, transliterate(kn), en, st["id"], phase=self.phase)
        if prefix:
            sep = PAUSE if reprompt else " "  # after an answer: pause before going back to the lesson
            turn = TutorTurn(
                f"{prefix.kn}{sep if prefix.kn else ''}{turn.kn}".strip(),
                f"{prefix.roman}{sep if prefix.roman else ''}{turn.roman}".strip(),
                f"{prefix.en}{sep if prefix.en else ''}{turn.en}".strip(),
                st["id"], prefix.action, prefix.passed, prefix.student, prefix.student_lang,
                phase=self.phase,
            )
        self._log(TUTOR, turn.kn)
        return turn

    def opening(self, welcome_lessons: int = 0) -> TutorTurn:
        """The tutor starts the class with a greeting, or welcomes the student back mid-lesson.

        AuTut says it in English first, pauses, then says it in Kannada. welcome_lessons > 0: a new
        learner; AuTut first introduces itself (English, pause, Kannada), with that many lessons."""
        if self.step_idx == 0:
            turn = self._prompt_turn()
        else:
            welcome = "ಮತ್ತೆ ಸ್ವಾಗತ!"
            turn = self._prompt_turn(prefix=TutorTurn(
                welcome, transliterate(welcome), WELCOME_BACK_EN, self.step["id"]),
                announce=True)
        # At the start of a lesson AuTut speaks ONLY the English (as the learner asked): no Kannada
        # version after it, and no Kannada words said by the Kannada voice inside it. The screen still
        # shows the Kannada. The key phrases are not read out here (the English voice can't say them);
        # the card lists them and "repeat after me" says each one in Kannada right after.
        # The "Step 1 of 4, concept intro." label stays on screen but is not read out.
        spoken = re.sub(r"^Step \w+ of \w+, [^.]*\.\s*", "", turn.en)
        intro_kn = turn.kn if (self.step_idx == 0 and INTRO_KANNADA and INTRO_LEAD_KN in turn.kn) else ""
        spoken = re.sub(rf"^{re.escape(INTRO_LEAD_EN)}.*$", INTRO_SPOKEN_EN_NOW if intro_kn else INTRO_SPOKEN_EN,
                        spoken, flags=re.M)
        spoken = re.sub(r"^Today: .*$", lambda m: self._spoken_today(m.group(0)), spoken, count=1, flags=re.M)
        spoken = spoken.replace(READY_LINE_EN, READY_LINE_SPOKEN)
        if self.step_idx > 0:
            # Welcome back mid-lesson: like any later turn, Kannada words inside the English (a name
            # like Ravi) are said by the Kannada voice, not dropped ("I am, the boy next to you").
            turn.speak_en = without_kannada(spoken)
            turn.speak_en_kn = self.spoken_vocab(turn.kn)
        else:
            turn.speak_en = without_kannada(spoken, self.spoken_vocab())
            turn.speak_en_kn = {}
        turn.speech = [("en", turn.speak_en)]
        if intro_kn:
            # Then the intro in Kannada; app.send_turn says each key phrase on its own and the card
            # highlights it (it looks for INTRO_LEAD_KN, "ಇವತ್ತಿನ ಪಾಠದ ಮುಖ್ಯ ಮಾತುಗಳು.").
            turn.speech.append(("kn", intro_kn))
        elif self.step_idx > 0:
            # Welcome back mid-lesson: after the English, the step itself in Kannada (without
            # "ಮತ್ತೆ ಸ್ವಾಗತ!", already said in English), so the learner hears the phrase to repeat
            # or the question to answer, as on every later turn.
            step_kn = turn.kn[len(welcome):].strip() if turn.kn.startswith(welcome) else turn.kn
            if kannada_only(step_kn):
                turn.speech.append(("kn", step_kn))
        if welcome_lessons > 0:
            w_kn, w_en = welcome_lines(welcome_lessons)
            turn.speech = [("en", w_en)] + turn.speech
            turn.kn = f"{w_kn}{PAUSE}{turn.kn}"
            turn.roman = transliterate(turn.kn)
            turn.en = f"{w_en}\n\n{turn.en}"
            turn.action = "welcome"
        return self.annotate(turn)

    def _spoken_today(self, line: str) -> str:
        """The "Today: ..." line for the English voice. A summary that has Kannada in it (script or
        romanized words) would read badly once the Kannada is cut out, so the lesson title is said
        instead; failing that, the kind of lesson ("Today: a lesson on shopping.")."""
        from flow import TRACK_LABELS, track_of
        vocab = self.spoken_vocab()
        label = TRACK_LABELS.get(track_of(self.lesson), "")
        for text in (line, f"Today: {self.lesson.get('title', '')}", f"Today: a lesson on {label.lower()}." if label else ""):
            if text.strip() not in ("", "Today:") and without_kannada(text, vocab) == text:
                return text
        return ""

    def _record(self, result: str) -> None:
        self.results[self.step["id"]] = result

    def mastery_score(self) -> Optional[dict]:
        """{"right": steps of the mastery check passed first time, "total": its steps}, or None."""
        ids = [st["id"] for st in self.lesson["steps"] if st.get("phase") == "mastery"]
        if not ids:
            return None
        return {"right": sum(1 for i in ids if self.results.get(i) == "first_try"), "total": len(ids)}

    def _end_question(self) -> tuple[str, str]:
        return END_ASK if self.has_next else END_ASK_LAST

    def _finish(self, feedback: TutorTurn) -> TutorTurn:
        """The last step was passed: close the lesson and ask what the student wants next."""
        self.done = True
        ask_kn, ask_en = self._end_question()
        score = self.mastery_score()
        result = f" Mastery check: {score['right']} of {score['total']} right first time." if score else ""
        feedback.kn = f"{feedback.kn} {ask_kn}".strip()
        feedback.roman = transliterate(feedback.kn)
        feedback.en = f"{feedback.en}{result}\n{ask_en}".strip()
        feedback.lesson_done, feedback.state, feedback.phase = True, "END", "end"
        feedback.choices = self._choices()
        feedback.mastery = score
        self._log(TUTOR, feedback.kn)
        return feedback

    def _choices(self) -> list:
        return [c for c in END_CHOICES if self.has_next or c != "next"]

    def _end_turn(self, student_text: str, lang: str) -> Optional[TutorTurn]:
        """After the lesson: the student's next / repeat / stop pick, or None if it wasn't one."""
        choice = end_choice(student_text, lang)
        if choice == "next" and not self.has_next:
            choice = None
        if not choice:
            return None
        self.choice = choice
        kn, en = END_REPLY[choice]
        print(f"[Turn] end of lesson heard='{student_text}' [{lang}] -> {choice}")
        self._log(TUTOR, kn)
        return TutorTurn(kn, transliterate(kn), en, "END", action="choice", student=student_text,
                         student_lang=lang, lesson_done=True, phase="end", choice=choice,
                         mastery=self.mastery_score())

    def _build_messages(self, student_text: str, lang: str, score: float) -> list[dict]:
        st = self.step
        example = (st.get("expected_kn") or [""])[0]
        context = {
            "lesson": self.lesson.get("title", ""),
            "phase": PHASE_LABELS.get(phase_of(st), ""),
            "current_step": {
                "id": st["id"],
                "lela_asked_kn": st["tutor_kn"],
                "lela_asked_en": st["tutor_en"],
                "goal": st["goal_en"],
                "example_answer_kn": example,
                **({"example_words_any_choice_is_fine": sorted(open_words(st))} if st.get("open_words") else {}),
                "hint_en": st["hint_en"],
            },
            "attempts_so_far": self.attempts,
            "max_attempts": st.get("max_attempts", 3),
            "recent_conversation": self.history,
            "student_turn": {
                "language": "English" if lang == "en" else "Kannada",
                "text": student_text,
            },
        }
        # Only meaningful when the step has fixed expected phrases; a 0 for an open answer
        # ("where are you from?") made the LLM reject correct replies.
        if st.get("expected_kn") and st.get("match") != "llm":
            context["student_turn"]["similarity_to_expected"] = round(score, 2)
        return [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": json.dumps(context, ensure_ascii=False, indent=1)},
        ]

    def _fallback(self, score: float) -> dict:
        """Deterministic reply when the LLM is down or returns junk."""
        st = self.step
        if score >= FUZZY_PASS:
            return {"action": "advance", "say_kn": "ಚೆನ್ನಾಗಿದೆ!", "say_en": "Well done!"}
        return {"action": "retry", "say_kn": st["hint_kn"], "say_en": st["hint_en"]}

    async def _answer_call(self, student_text: str) -> Optional[dict]:
        """Separate LLM call that only answers the student's question."""
        if self.chat:
            msgs = [{"role": "system", "content": ANSWER_TEXT_PROMPT}]
            for q, a in ANSWER_EXAMPLES:
                msgs += [{"role": "user", "content": q}, {"role": "assistant", "content": a}]
            msgs.append({"role": "user", "content": student_text})
            raw = ""
            try:
                raw = await self.chat(msgs)
            except Exception as err:
                print(f"[LLM] answer call failed: {err}")
            answer = clean_answer(raw)
            if not answer:
                print(f"[LLM] unusable answer: {raw!r}")
                return None
            return {"say_en": answer, "say_kn": ""}
        context = {
            "lesson": self.lesson.get("title", ""),
            "lesson_finished": self.done,
            "current_step_en": "" if self.done else self.step["tutor_en"],
            "recent_conversation": self.history,
            "student_said": student_text,
        }
        try:
            return parse_llm_json(await self.llm([
                {"role": "system", "content": ANSWER_PROMPT},
                {"role": "user", "content": json.dumps(context, ensure_ascii=False, indent=1)},
            ]))
        except Exception as err:
            print(f"[LLM] answer call failed: {err}")
            return None

    async def _translate(self, en: str) -> str:
        """English -> Kannada via the translator; "" when there is none or it fails."""
        if self.translate and en:
            try:
                return kannada_only(await self.translate(en))
            except Exception as err:
                print(f"[Translate] failed: {err}")
        return ""

    async def _kannada_answer(self, say_en: str, llm_kn: str) -> str:
        """Kannada to speak for an answer: translated from the English when possible."""
        return await self._translate(say_en) or llm_kn

    def _advance(self, feedback: TutorTurn, result: str = "passed") -> TutorTurn:
        """Move to the next step (or finish) after this feedback."""
        self._record(result)
        self.attempts = 0
        feedback.action, feedback.passed = "advance", True
        if self.step_idx + 1 >= len(self.lesson["steps"]):
            return self._finish(feedback)
        self.step_idx += 1
        return self._prompt_turn(prefix=feedback, announce=True)

    async def _english_answer_turn(self, student_text: str, lang: str, accepted: bool) -> TutorTurn:
        """The student answered the step in English: AuTut says it in Kannada for them."""
        st = self.step
        said = student_text.rstrip(".! ")
        kn = await self._translate(said)
        if not kn:  # no translator: fall back to the step's hand-checked hint
            kn, roman, en = st["hint_kn"], transliterate(st["hint_kn"]), st["hint_en"]
        else:
            roman = transliterate(kn)
            en = f'In Kannada, "{said}" is: {roman}'
        en = en.rstrip(". ")
        repeat = self.english_answers != "accept"
        self.attempts += 1
        if repeat and self.attempts < st.get("max_attempts", 3):
            if kn != st["hint_kn"]:
                kn, en = f"ಕನ್ನಡದಲ್ಲಿ ಹೀಗೆ ಹೇಳಿ: {kn}", f"{en}. Now say it in Kannada."
            else:
                en += "."
            print(f"[Turn] step={st['id']} english answer heard='{student_text}' -> repeat '{kn}'")
            self._log(TUTOR, kn)
            return TutorTurn(kn, transliterate(kn), en, st["id"], action="retry", passed=False,
                             student=student_text, student_lang=lang)
        # "accept" mode, a good answer, or out of attempts: model it in Kannada and move on.
        if accepted or not repeat:
            kn, en = f"ಚೆನ್ನಾಗಿದೆ! ಕನ್ನಡದಲ್ಲಿ: {kn}", f"Well done! {en}."
        else:
            kn, en = f"ಪರವಾಗಿಲ್ಲ. {kn}", f"No problem. {en}. Let's continue."
        print(f"[Turn] step={st['id']} english answer heard='{student_text}' -> advance '{kn}'")
        return self._advance(TutorTurn(kn, transliterate(kn), en, st["id"], student=student_text, student_lang=lang),
                             "passed" if (accepted or not repeat) else "shown")

    async def _answer_turn(self, student_text: str, lang: str, decision: Optional[dict]) -> TutorTurn:
        """Answer a side question in Kannada (English on screen), then carry on with the lesson."""
        if lang == "en" and _LANG_Q.search(student_text) and english_word(student_text):
            # "How do you say student in Kannada?": the English says the same word AuTut then
            # teaches, not whatever the LLM made of the question (it once scolded the student
            # for not saying the lesson's phrase while the Kannada taught the right word).
            word = english_word(student_text)
            phrase, note = WORD_FORMS.get(word.lower(), ("", ""))
            phrase = phrase or await self._phrase_asked(student_text)
            if phrase:
                say_en = f"In Kannada, {word} is {phrase} ({transliterate(phrase)})."
                if note:
                    kn_note = re.search(r"[\u0C80-\u0CFF]+", note).group(0)
                    note = note.replace(kn_note, f"{kn_note} ({transliterate(kn_note)})")
                    say_en += f" {note[0].upper()}{note[1:]}."
                return self._start_practice(phrase, say_en, student_text, lang)
        if self.chat or not decision or not decision.get("say_en"):
            decision = await self._answer_call(student_text)  # plain-text call: better answers
        if not decision or not decision.get("say_en"):
            # The LLM gave nothing usable (see the [LLM] line above in the log).
            decision = {"say_kn": "ಕ್ಷಮಿಸಿ, ದಯವಿಟ್ಟು ಮತ್ತೊಮ್ಮೆ ಕೇಳಿ.", "say_en": "Sorry, please ask me again."}
        say_en = decision["say_en"]
        if lang == "en" and _LANG_Q.search(student_text):
            phrase = await self._phrase_asked(student_text)
            if phrase:
                return self._start_practice(phrase, say_en, student_text, lang)
        say_kn = await self._kannada_answer(say_en, decision.get("say_kn", ""))
        print(f"[Turn] answer heard='{student_text}' [{lang}] en='{say_en}' spoken='{say_kn}'")
        state = "END" if self.done else self.step["id"]
        feedback = TutorTurn(say_kn, transliterate(say_kn), say_en, state, action="answer",
                             student=student_text, student_lang=lang, lesson_done=self.done,
                             phase=self.phase)
        if self.done:
            # Answered; now the end-of-lesson question again.
            ask_kn, ask_en = self._end_question()
            feedback.kn = f"{feedback.kn}{PAUSE}{ask_kn}".strip()
            feedback.roman, feedback.en = transliterate(feedback.kn), f"{feedback.en}\n{ask_en}"
            feedback.choices = self._choices()
            self._log(TUTOR, feedback.kn)
            return self._english_first(feedback, say_en, ask_kn, lang)
        turn = self._prompt_turn(prefix=feedback, reprompt=True)
        rest = turn.kn[len(feedback.kn):].strip() if turn.kn.startswith(feedback.kn) else turn.kn
        return self._english_first(turn, say_en, rest, lang)

    @staticmethod
    def _english_first(turn: TutorTurn, say_en: str, kn_after: str, lang: str) -> TutorTurn:
        """The student asked in English: AuTut answers aloud in English, then goes on in Kannada.
        (The Kannada of the answer stays on screen.)"""
        if lang == "en" and say_en:
            turn.speech = [("en", say_en)] + ([("kn", kn_after)] if kannada_only(kn_after) else [])
        return turn

    async def _phrase_asked(self, student_text: str) -> str:
        """The Kannada the student asked about: a phrase of this lesson they wrote in English
        letters, else the translation of "How do you say <English>?", else ""."""
        phrase = lesson_phrase_in(student_text, self.lesson)
        if not phrase and phrase_to_say(student_text):
            phrase = await self._translate(phrase_to_say(student_text))
        return kannada_only(phrase or "").strip(" .,!?")

    def _start_practice(self, phrase: str, say_en: str, student_text: str, lang: str) -> TutorTurn:
        """Answer about a Kannada word, then (after a pause) ask the student to say it.
        The lesson step and its attempts stay as they were."""
        self.practice = {"kn": phrase, "tries": 0}
        roman = transliterate(phrase)
        kn = f"{phrase}.{PAUSE}{PRACTICE_ASK[0]} {phrase}"
        en = f"{say_en}\n{PRACTICE_ASK[1]} {roman}"
        print(f"[Turn] step={self.step['id']} question heard='{student_text}' -> practise '{phrase}'")
        self._log(TUTOR, kn)
        turn = TutorTurn(kn, transliterate(kn), en, "END" if self.done else self.step["id"], action="practice",
                         student=student_text, student_lang=lang, phase=self.phase, lesson_done=self.done)
        return self._english_first(turn, say_en, kn, lang)

    async def _practice_reply(self, student_text: str, lang: str) -> Optional[TutorTurn]:
        """The student's try at the practice phrase. None: it was a new question, handle it normally."""
        phrase = self.practice["kn"]
        if lang == "en" and looks_like_question(student_text):
            self.practice = None
            return None
        if lang == "en" and _ACK.match(student_text):
            # "Okay": not a try yet. Ask again without counting it.
            kn = f"{PRACTICE_ASK[0]} {phrase}"
            self._log(TUTOR, kn)
            return TutorTurn(kn, transliterate(kn), f"Please say it in Kannada: {transliterate(phrase)}",
                             "END" if self.done else self.step["id"], action="practice", student=student_text,
                             student_lang=lang, phase=self.phase, lesson_done=self.done)
        if lang == "en" and _SKIP.search(student_text):
            ok = ("", "")
        else:
            score = max(match_score(student_text, [phrase], "contains") if lang == "kn" else 0.0,
                        roman_similarity(student_text, phrase))
            self.last_score = score
            print(f"[Turn] practice '{phrase}' heard='{student_text}' [{lang}] score={score:.2f}")
            if score >= PRACTICE_PASS:
                ok = PRACTICE_OK
            elif self.practice["tries"] == 0:
                self.practice["tries"] = 1
                kn = f"{PRACTICE_AGAIN[0]} {phrase}"
                self._log(TUTOR, kn)
                return TutorTurn(kn, transliterate(kn), f"{PRACTICE_AGAIN[1]} {transliterate(phrase)}",
                                 self.step["id"], action="practice", student=student_text,
                                 student_lang=lang, phase=self.phase)
            else:
                ok = PRACTICE_SHOWN
        self.practice = None
        feedback = TutorTurn(ok[0], transliterate(ok[0]) if ok[0] else "", ok[1], self.step["id"],
                             action="practice", student=student_text, student_lang=lang, phase=self.phase)
        if self.done:  # practised after the lesson: back to "next lesson, repeat, or stop?"
            ask_kn, ask_en = self._end_question()
            feedback.kn = f"{feedback.kn}{PAUSE if feedback.kn else ''}{ask_kn}"
            feedback.roman, feedback.en = transliterate(feedback.kn), f"{feedback.en}\n{ask_en}".strip()
            feedback.state, feedback.lesson_done, feedback.choices = "END", True, self._choices()
            self._log(TUTOR, feedback.kn)
            return feedback
        return self._prompt_turn(prefix=feedback, reprompt=True)

    async def _ready_turn(self, student_text: str, lang: str) -> TutorTurn:
        """Concept intro: a question is answered first; anything else means "ready", move on."""
        if lang == "en" and looks_like_question(student_text):
            if _HELP.search(student_text) and not phrase_to_say(student_text):
                return self._kannada_help_turn(student_text)  # "repeat please" / "what do I say?"
            return await self._answer_turn(student_text, lang, None)
        if lang == "kn" and _KN_HELP.search(student_text):
            return self._kannada_help_turn(student_text)
        kn = "ಸರಿ, ಶುರು ಮಾಡೋಣ!"
        print(f"[Turn] step={self.step['id']} heard='{student_text}' [{lang}] -> ready")
        return self._advance(TutorTurn(kn, transliterate(kn), "Great, let's begin!", self.step["id"],
                                       student=student_text, student_lang=lang, phase=self.phase),
                             "first_try")

    def _known_words(self) -> dict:
        """{Kannada: (English meaning, simpler Kannada or "", note or "")} for every Kannada word
        or phrase the student may have heard in this lesson: AuTut's own words, the lesson's
        phrases (with their English), and the words of what AuTut said at this step."""
        out = {kn: v for kn, v in AUTUT_WORDS.items()}
        for st in self.lesson["steps"]:
            pairs = []
            if st.get("expected_kn"):
                pairs.append((st["expected_kn"][0], st.get("phrase_en", "")))
            kp = key_phrase(st)
            if kp:
                pairs.append(kp)
            for kn, en in pairs:
                kn = kannada_only(kn).strip(" .,!?")
                if kn and kn not in out:
                    out[kn] = (en or "", "", "")
        if not self.done:
            for kn in kannada_only(self.step.get("tutor_kn", "")).split():
                kn = kn.strip(" .,!?")
                if kn and kn not in out:
                    out[kn] = ("", "", "")      # meaning still to be found (LLM / translator)
        return out

    def _resolve_word(self, word: str) -> Optional[tuple[str, tuple]]:
        """The Kannada word the student asked about ("Siddave" -> ಸಿದ್ಧವೇ) and what is known of it."""
        known = self._known_words()
        clean = kannada_only(word).strip(" .,!?") if has_kannada(word) else word
        if clean in known:
            return clean, known[clean]
        best, best_sim = None, 0.0
        for kn in known:
            sim = _sound_sim(clean, kn)
            if sim > best_sim or (sim == best_sim and best and len(kn) > len(best)):
                best, best_sim = kn, sim
        n = len(_sound_key(clean))
        if best and n >= 3 and best_sim >= (WORD_PASS if n >= 5 else 0.95):
            return best, known[best]
        if has_kannada(word) and clean:
            return clean, ("", "", "")          # a Kannada word AuTut did not say: still explain it
        return None

    async def _meaning_turn(self, student_text: str, lang: str, kn: str, info: tuple) -> TutorTurn:
        """"What is ಸಿದ್ಧವೇ?": AuTut says what the word means (English and Kannada), briefly,
        then asks the current step again in its short form. No attempt is used."""
        en_meaning, kn_simple, note = info
        roman = transliterate(kn)
        if not en_meaning:
            decision = await self._answer_call(
                f"What does the Kannada word {kn} ({roman}) mean in English? Answer in a few words only.")
            en_meaning = (decision or {}).get("say_en", "").strip()
            en_meaning = re.sub(r"^.*?\bmeans?\s+", "", en_meaning, flags=re.I) if " mean" in en_meaning else en_meaning
            en_meaning = en_meaning.strip(" .'\"")
        if en_meaning:
            say_en = f"{kn} ({roman}) means '{en_meaning}'." + (f" {note}" if note else "")
        else:   # no LLM answer: point at the line it came from, which has its English
            line = (self.step.get("tutor_en") or "").strip().split("\n")[-1] if not self.done else ""
            say_en = (f"{kn} ({roman}) is part of what I just said: \"{line}\"" if line
                      else f"{kn} ({roman}) is a Kannada word from this lesson.")
        if not kn_simple and en_meaning and not has_kannada(en_meaning):
            kn_simple = await self._translate(en_meaning)
        kn_simple = kannada_only(kn_simple).strip()
        say_kn = f"{kn} ಅಂದರೆ {kn_simple}" if kn_simple and kn_simple != kn else f"{kn}."
        print(f"[Turn] step={self.step['id']} meaning of '{kn}' heard='{student_text}' [{lang}] -> '{say_en}'")
        feedback = TutorTurn(say_kn, transliterate(say_kn), say_en, self.step["id"], action="answer",
                             student=student_text, student_lang=lang, phase=self.phase)
        turn = self._prompt_turn(prefix=feedback, reprompt=True)
        rest = turn.kn[len(feedback.kn):].strip() if turn.kn.startswith(feedback.kn) else turn.kn
        if lang == "en":
            turn.speech = [("en", say_en), ("kn", f"{say_kn}{PAUSE}{rest}")]
        return turn

    def _kannada_help_turn(self, student_text: str) -> TutorTurn:
        """The student asked for help with this step (often in Kannada): AuTut gives the hint
        slowly, in Kannada with English on screen, then asks the same question again.
        No attempt is used, and the lesson stays on this step."""
        st = self.step
        student_lang = "kn" if has_kannada(student_text) else "en"
        if self.phase == "concept":
            # The intro again, said slowly, but the card stays short: the key phrases are already
            # on the phrase cards, so the detour card does not list them all again.
            kn = f"ಸರಿ, ನಿಧಾನವಾಗಿ ಹೇಳುತ್ತೇನೆ.{PAUSE}{st['tutor_kn']}"
            en = ("Sure, I'll say it again slowly. The key phrases are on the cards below.\n"
                  f"{st.get('reprompt_en') or st['hint_en']}")
            print(f"[Turn] step={st['id']} help request heard='{student_text}' -> intro again, short card")
            self._log(TUTOR, kn)
            return TutorTurn(kn, transliterate(kn), en, st["id"], action="explain", student=student_text,
                             student_lang=student_lang, phase=self.phase)
        kn = "ಸರಿ, ನಿಧಾನವಾಗಿ ಹೇಳುತ್ತೇನೆ." + (f" {kannada_only(st['hint_kn'])}" if st.get("match") != "any" else "")
        en = f"Sure, slowly. {st['hint_en']}"
        print(f"[Turn] step={st['id']} help request heard='{student_text}' -> hint, then same question")
        feedback = TutorTurn(kn, transliterate(kn), en, st["id"], action="explain", student=student_text,
                             student_lang=student_lang, phase=self.phase)
        return self._prompt_turn(prefix=feedback)

    # ------------------------------------------------------------ screen helpers

    def focus(self) -> Optional[dict]:
        """What the phrase card shows now. kind:
        "practice" (say-it-after-me inside a question), "repeat" (guided repetition),
        "question" (roleplay / mastery / wrap-up: AuTut's question; roleplay also carries the
        model "answer", which the page hides until asked), "phrases" (concept intro), or None."""
        def card(kn: str, en: str = "") -> dict:
            return {"kn": kn, "roman": transliterate(kn), "en": en}
        if self.practice:
            return dict(card(self.practice["kn"]), kind="practice")
        if self.done:
            return None
        st, phase = self.step, self.phase
        if phase == "concept":
            items = [card(x["expected_kn"][0], x.get("phrase_en", ""))
                     for x in self.lesson["steps"] if phase_of(x) == "repeat" and x.get("expected_kn")]
            return {"kind": "phrases", "items": items} if items else None
        if phase == "repeat" and st.get("expected_kn"):
            return dict(card(st["expected_kn"][0], st.get("phrase_en", "")), kind="repeat")
        en = (st.get("tutor_en") or "").strip().split("\n")[-1]
        out = dict(card(kannada_only(st.get("tutor_kn", "")).strip(), en), kind="question")
        if phase == "roleplay":
            kp = key_phrase(st)
            if kp:
                out["answer"] = card(*kp)
        return out

    def position(self) -> Optional[dict]:
        """{"phase", "i", "n"}: the current step is number i of n steps in its phase."""
        if self.done:
            return None
        phase = self.phase
        ids = [k for k, x in enumerate(self.lesson["steps"]) if phase_of(x) == phase]
        return {"phase": phase, "i": ids.index(self.step_idx) + 1 if self.step_idx in ids else 1, "n": len(ids)}

    def lesson_phrases(self) -> dict:
        """{romanized: Kannada} for the phrases this lesson teaches (as they appear in its English)."""
        out = {}
        for st in self.lesson["steps"]:
            if phase_of(st) == "repeat" and st.get("expected_kn"):
                kn = st["expected_kn"][0]
            else:
                kp = key_phrase(st) if phase_of(st) == "roleplay" else None
                kn = kp[0] if kp else ""
            if kn:
                out[transliterate(kn)] = kn
        return out

    def spoken_vocab(self, extra: str = "") -> dict:
        """{romanized: Kannada} for every Kannada word and phrase in this lesson (and in `extra`),
        so romanized Kannada inside AuTut's English ("the word here is Idu") is said by the
        Kannada voice, not read as English ("Ai-du"). Each is listed with its diacritics and
        without ("eenu" and "enu"); romanizations that are also English words ("mane") are left out."""
        if self._vocab is None:
            self._vocab = {}
            _collect_kannada(self.lesson, self._vocab)
        out = dict(self._vocab)
        _collect_kannada(extra, out)
        return out

    def annotate(self, turn: TutorTurn) -> TutorTurn:
        """Add what the screen needs (phrase card, place in the phase, score) to a turn."""
        turn.focus, turn.position = self.focus(), self.position()
        if turn.speak_en_kn is None:   # the opening sets its own (its key phrases are timed)
            turn.speak_en_kn = self.spoken_vocab(f"{turn.kn} {turn.en} {turn.student if turn.student_lang == 'kn' else ''}")
        if turn.student and turn.score is None:
            turn.score = self.last_score
        return turn

    # What changes when the student answers: saved before an answer, put back by "Redo my answer".
    _UNDO_FIELDS = ("step_idx", "attempts", "history", "done", "turns", "results", "choice",
                    "practice", "last_score", "errors")

    def _tag(self, tag: str, student: str, expected: str = "") -> None:
        """The Assessor: note what went wrong in this attempt (see `errors`)."""
        st = self.step
        self.errors.append({"step": st["id"], "phase": self.phase, "tag": tag, "said": student,
                            "expected": expected or (st.get("expected_kn") or [""])[0]})

    def snapshot(self) -> dict:
        """The session's state now, for restore(): taking back an answer ended by mistake."""
        return {k: copy.deepcopy(getattr(self, k)) for k in self._UNDO_FIELDS}

    def restore(self, snap: dict) -> None:
        """Back to a snapshot(): the answer after it (and AuTut's feedback) never happened."""
        for k, v in snap.items():
            setattr(self, k, copy.deepcopy(v))

    def redo_turn(self, asked: Optional[TutorTurn]) -> TutorTurn:
        """After restore(): "Okay, say it again", then AuTut asks again what it asked before the
        answer that was taken back (asked). A long turn (the lesson opening, an English answer)
        is not said again in full: just the current step's question."""
        lead = TutorTurn(REDO[0], transliterate(REDO[0]), REDO[1], self.step["id"], action="redo")
        if asked is None or asked.speech or self.done:
            if self.done:
                return self.annotate(lead)
            st = self.step   # the step's short form if it has one (not the whole lesson intro again)
            kn = st.get("reprompt_kn") or st["tutor_kn"]
            en = (st.get("reprompt_en") if "reprompt_kn" in st else None) or st["tutor_en"]
            kn = f"{REDO[0]}{PAUSE}{kn}"
            turn = TutorTurn(kn, transliterate(kn), f"{REDO[1]}\n{en}", st["id"], action="redo", phase=self.phase)
            self._log(TUTOR, turn.kn)
            return self.annotate(turn)
        turn = dataclasses.replace(
            asked, kn=f"{REDO[0]}{PAUSE}{asked.kn}", roman=f"{lead.roman}{PAUSE}{asked.roman}",
            en=f"{REDO[1]}\n{asked.en}", passed=None, student=None, score=None,
            choice=None, focus=None, position=None, speak_en_kn=None)
        self._log(TUTOR, turn.kn)
        return self.annotate(turn)

    async def handle_student(self, student_text: str, lang: str = "kn") -> TutorTurn:
        self.last_score = None
        return self.annotate(await self._handle_student(student_text, lang))

    async def _handle_student(self, student_text: str, lang: str = "kn") -> TutorTurn:
        student_text = (student_text or "").strip()
        if lang == "en":
            student_text = fix_kannada(student_text)   # "in Canada?" -> "in Kannada?"
        if self.done:
            self._log("Student", f"{student_text} [{lang}]")
            if self.practice:
                turn = await self._practice_reply(student_text, lang)
                if turn:
                    return turn
            picked = self._end_turn(student_text, lang)
            if picked:
                return picked
            if lang == "en" and student_text and looks_like_question(student_text):
                # The lesson is over, but a question still gets a real answer.
                return await self._answer_turn(student_text, lang, None)
            ask_kn, ask_en = self._end_question()
            how = ", ".join(END_HOW[c] for c in self._choices())
            kn = f"{END_UNCLEAR[0]}{PAUSE}{ask_kn}"
            en = f"{END_UNCLEAR[1]} {ask_en}\nSay {how}. In English, say next, repeat or stop."
            print(f"[Turn] end of lesson heard='{student_text}' [{lang}] -> unclear, ask again")
            self._log(TUTOR, kn)
            return TutorTurn(kn, transliterate(kn), en, "END",
                             action="ask_choice", student=student_text, student_lang=lang,
                             lesson_done=True, phase="end", choices=self._choices())

        self._log("Student", f"{student_text} [{lang}]")
        if self.practice:
            turn = await self._practice_reply(student_text, lang)
            if turn:
                return turn
        st = self.step
        # The step's own answer can contain "help" words (ನನಗೆ ಅರ್ಥ ಆಗ್ಲಿಲ್ಲ, "I didn't understand", is
        # what a classroom lesson teaches): a clear match of the expected phrase is an answer, not a question.
        says_answer = (lang == "kn" and st.get("match") != "any" and bool(st.get("expected_kn"))
                       and match_score(student_text, graded_phrases(st), st.get("match", "contains")) >= FUZZY_PASS)
        word, sure = (None, False) if says_answer else word_meaning_asked(student_text, lang)
        if word:
            found = self._resolve_word(word)
            if found:
                return await self._meaning_turn(student_text, lang, *found)
            if sure and lang == "en":
                # "What does X mean?" about a word AuTut can't place: a real answer, not "Sure, slowly".
                return await self._answer_turn(student_text, lang, None)
        if st.get("match") == "any":
            return await self._ready_turn(student_text, lang)
        score = match_score(student_text, graded_phrases(st), st.get("match", "contains")) if lang == "kn" else 0.0
        self.last_score = score if lang == "kn" else None
        # In the placement check "I don't know" is a missed prompt, not a request for help.
        if lang == "kn" and score < FUZZY_PASS and _KN_HELP.search(student_text) and self.lesson.get("track") != "placement":
            return self._kannada_help_turn(student_text)
        if lang == "en" and _ACK.match(student_text):
            # "Okay" after an answer or a hint is not an attempt: ask the step again, nothing counted.
            print(f"[Turn] step={st['id']} acknowledgement heard='{student_text}' -> same question")
            return self._prompt_turn(prefix=TutorTurn("ಸರಿ.", "Sari.", "Okay. Now please answer in Kannada:",
                                                      st["id"], action="ack", student=student_text,
                                                      student_lang=lang, phase=self.phase))

        clear_match = lang == "kn" and score >= FUZZY_PASS
        near = run_together(student_text, st) if lang == "kn" and not clear_match else None
        if near:
            self._tag("run_together", student_text, near["model"])
            return self._near_miss_turn(student_text, lang, near, score)
        decision = None
        if clear_match and not self.llm_kannada:
            # The expected phrase was said (extra words such as "ನಮಸ್ಕಾರ" are fine). AuTut's praise is
            # vetted, so the LLM has nothing to add: skip the call (faster, and it can't derail).
            decision = {"action": "advance", "say_kn": "", "say_en": ""}
        else:
            try:
                decision = parse_llm_json(await self.llm(self._build_messages(student_text, lang, score)))
            except Exception as err:  # network / server errors: keep the lesson going
                print(f"[LLM] call failed: {err}")
        if decision is None:
            decision = self._fallback(score)

        # Guardrails: a clear match always passes; a clarification never costs an attempt.
        action = decision["action"]
        if clear_match and action != "advance":
            action = decision["action"] = "advance"
            decision.update(say_kn="ಚೆನ್ನಾಗಿದೆ!", say_en="Well done!")
        if lang == "kn" and action == "answer" and not looks_like_kn_question(student_text):
            # A Kannada reply that isn't a question is an attempt at the step, not a side question.
            action = decision["action"] = "retry"
        wrong = None
        if lang == "kn" and not clear_match and st.get("expected_kn"):
            wrong = wrong_word(student_text, graded_phrases(st), st.get("match", "contains"))
            if wrong and action == "advance":
                # The LLM accepted a sentence with a wrong key word ("ನನ್ನ ಮಗಳು" for "ನನ್ನ ಮಗ").
                print(f"[Turn] step={st['id']} advance vetoed: said '{wrong[1]}' for '{wrong[0]}'")
                action = decision["action"] = "retry"
        if action == "answer":
            return await self._answer_turn(student_text, lang, decision)
        if lang == "en":
            if action == "explain" and not _HELP.search(student_text):
                # Not about this step (e.g. "When is the next class?"): give a real answer.
                return await self._answer_turn(student_text, lang, None)
            if action in ("advance", "retry") and looks_like_question(student_text):
                # An English question is never an answer: answer it instead of grading it.
                return await self._answer_turn(student_text, lang, None)
            if action in ("advance", "retry") and score < FUZZY_PASS:
                self._tag("answered_in_english", student_text)
                return await self._english_answer_turn(student_text, lang, accepted=(action == "advance"))
        if score >= FUZZY_PASS and action == "retry":
            action = "advance"
            decision.update(say_kn="ಚೆನ್ನಾಗಿದೆ!", say_en="Well done!")
        if action == "retry":
            if lang == "kn":
                self._tag("wrong_word" if wrong else "close" if score >= 0.5 else "off_target",
                          student_text, wrong[0] if wrong else "")
            self.attempts += 1
            if self.attempts >= st.get("max_attempts", 3):
                # Model the answer and move on rather than looping forever.
                action = "advance"
                decision.update(
                    say_kn=f"ಪರವಾಗಿಲ್ಲ. {st['hint_kn']}",
                    say_en=f"No problem. {st['hint_en']} Let's continue.",
                )

        llm_kn = decision["say_kn"]
        if not self.llm_kannada:
            self.turns += 1
            if action == "advance" and not decision["say_kn"].startswith("ಪರವಾಗಿಲ್ಲ"):
                decision["say_kn"], decision["say_en"] = PRAISE[self.turns % len(PRAISE)]
            elif action == "retry":
                decision["say_kn"], decision["say_en"] = st["hint_kn"], st["hint_en"]
                if wrong:
                    need, said = transliterate(wrong[0]), transliterate(wrong[1])
                    # Kannada script, romanized in brackets: the Kannada voice says both words
                    # (the English voice read "Idu" as "Ai-du").
                    need, said = f"{wrong[0]} ({need})", f"{wrong[1]} ({said})"
                    note = (f"Not quite: you said {said}, but the word here is {need}."
                            if _word_sim(*wrong) >= 0.4 else f"Not quite: the answer needs the word {need}.")
                    decision["say_en"] = f'{note} {st["hint_en"]}'
            elif action == "explain":
                # "How do you say I am fine?" / "How do I pronounce chennagiddini?": AuTut says the
                # phrase, pauses, has the student say it, then goes back to the step's question.
                phrase = await self._phrase_asked(student_text) if lang == "en" else ""
                if phrase:
                    return self._start_practice(phrase, decision["say_en"], student_text, lang)
                # Otherwise: the step's hint, then the same question again.
                decision["say_kn"] = kannada_only(st["hint_kn"]) if lang == "en" else ""
        slip = (dative_slip(student_text, st)
                if lang == "kn" and action == "advance" and not decision["say_kn"].startswith("ಪರವಾಗಿಲ್ಲ") else None)
        if slip:
            # "ನಿನ್ನೆ ನಾನು ಊರು ಹೋಗಿದ್ದೆ": any place is right, but 'to' a place takes -ಗೆ (ಊರಿಗೆ).
            said, fixed = slip
            print(f"[Turn] step={st['id']} accepted; dative note '{said}' -> '{fixed}'")
            decision["say_en"] = (f'{decision["say_en"] or "Well done!"} One small point: going to a place '
                                  f'takes -ge (to), so say {fixed} ({transliterate(fixed)}) rather than '
                                  f'{said} ({transliterate(said)}).')
        if not decision["say_en"]:  # empty or garbled LLM English: a vetted line instead
            decision["say_en"] = ("Well done!" if action == "advance" else st["hint_en"])
        print(f"[Turn] step={st['id']} heard='{student_text}' [{lang}] score={score:.2f} action={action} "
              f"llm_kn='{llm_kn}' spoken='{decision['say_kn']}'")

        say_kn = decision["say_kn"] if (decision["say_kn"] or action == "explain") else kannada_only(st["hint_kn"])
        feedback = TutorTurn(
            say_kn, transliterate(say_kn), decision["say_en"], st["id"],
            action=action, passed=(action == "advance"), student=student_text, student_lang=lang,
            phase=self.phase,
        )
        # Coaching (a retry, or "No problem, ..." after the last attempt) is SAID as shown: the
        # English explanation first (its Kannada words by the Kannada voice), then the Kannada.
        coach_en = feedback.en if (action == "retry" or say_kn.startswith("ಪರವಾಗಿಲ್ಲ")) else ""

        if action == "advance":
            self._record("first_try" if self.attempts == 0 else
                         "shown" if self.attempts >= st.get("max_attempts", 3) else "passed")
            self.attempts = 0
            return _spoken_as_shown(self._next_step(feedback), coach_en)

        if action == "explain":
            # Answer the question, then ask the same question again.
            return self._prompt_turn(prefix=feedback)

        self._log(TUTOR, feedback.kn)
        return _spoken_as_shown(feedback, coach_en)

    def _next_step(self, feedback: TutorTurn) -> TutorTurn:
        """The step was passed: on to the next step (or close the lesson after the last one)."""
        if self.step_idx + 1 >= len(self.lesson["steps"]):
            return self._finish(feedback)
        self.step_idx += 1
        return self._prompt_turn(prefix=feedback, announce=True)

    def _near_miss_turn(self, student_text: str, lang: str, near: dict, score: float) -> TutorTurn:
        """Right sentence, two words run together ("nimma maneyallide" for "nimma mane ellide"):
        count it, say in English and in Kannada how to say it, and go on."""
        st = self.step
        kn, en = near_miss_lines(student_text, near)
        print(f"[Turn] step={st['id']} heard='{student_text}' [{lang}] score={score:.2f} -> near-miss: "
              f"'{near['said']}' is '{near['a']}' + '{near['b']}' run together; advance with a tip")
        self.turns += 1
        self._record("passed")
        self.attempts = 0
        kn += PAUSE   # a pause before the next step's question
        feedback = TutorTurn(kn, transliterate(kn), en, st["id"], action="advance", passed=True,
                             student=student_text, student_lang=lang, phase=self.phase)
        return _spoken_as_shown(self._next_step(feedback), en)
