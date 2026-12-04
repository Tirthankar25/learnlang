"""Conversation mode: the student talks freely in Kannada with AuTut's avatar, AuTutA, on a scenario.

The page is conversation.html (served at /conversation; linked from the home screen). The student
picks a scenario (the curriculum tracks: Classroom, Family, Shopping, Travel, Education, Religious
places, Entertainment) and clicks "Start conversation". AuTutA opens with a hand-checked line for
that scenario, then replies to whatever the student says, in short and simple Bengaluru Kannada.

  * Clear (small mistakes are fine): AuTutA answers. If the student's Kannada had a mistake, the
    page shows the better way to say it under their line (shown only, never spoken).
  * Only guessable: AuTutA checks first: "<what it thinks they meant> ಅಂತ ಹೇಳಿದ್ರಾ?" (Did you say ...?).
    "ಹೌದು" / yes: AuTutA answers that. "ಇಲ್ಲ" / no: AuTutA asks them to say it again, slowly.
  * Not clear at all, or nothing heard: AuTutA says so (hand-written lines) and asks again.
  * "ಮತ್ತೆ ಸಿಗೋಣ" (matte sigōṇa), "ಹೋಗಿ ಬರ್ತೀನಿ", "bye" and the like end it: AuTutA says
    "ಮತ್ತೆ ಸಿಗೋಣ!" and the page's button goes back to "Start conversation".

AuTutA never speaks the LLM's own Kannada: Llama 3.1 8B writes broken Kannada, and long Kannada
prompts make it break down in float16 on the 2080 Ti ("!!!!!!", random words). So the model gets
everything in English letters and answers in English: what the student meant, what to say back,
and which checked lesson line fits best. AuTutA then says a Sarvam translation of that English
reply (when SARVAM_API_KEY is set), or the checked lesson line. "Better:" and "did you say ...?"
use only checked lesson sentences that sound like the student's own words. Everything else AuTutA
says (opening lines, "didn't catch that", goodbye) is hand-written below. AuTutA speaks Kannada
only; the English meaning is shown on the page, not spoken.

Logging (for later LLM post-training), off unless LOG_CONVERSATION=1 (or LELA_LOG_CONVERSATION=1):

  conversation_logs/<learner>/<YYYY-MM-DD>/<id>.jsonl       events as they happen: start, turn, end
  conversation_logs/<learner>/<YYYY-MM-DD>/<id>/<n>_kn.webm the student's recordings (as the browser sent them)
  conversation_logs/dataset.jsonl                           one line per finished conversation, in
      chat format: {"id", "user", "scenario", "system", "messages": [{"role": "assistant",
      "content": <Kannada>, "en", "status", ...}, {"role": "user", "content": <ASR text>,
      "audio": <wav path relative to conversation_logs/>, "lang", "typed"}, ...]}
  The folder is LELA_CONV_LOG_DIR (default ./conversation_logs).

The logic here is plain Python (no torch / FastAPI at import), so test_conversation.py can test it;
register() adds the page, /api/scenarios and the /ws/conversation websocket to app.py's server.
"""


import asyncio
import json
import os
import re
import threading
import time
import unicodedata
import uuid
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from datetime import datetime, timezone
from typing import Awaitable, Callable, Optional

from translit import has_kannada, transliterate

NAME = "AuTutA"
VERSION = "2026-12-01h keep the model's Kannada when it repeats a question"   # printed at startup: shows which file is running
DOUBT_SHARE = 0.6       # this share of unknown words: AuTutA checks "did you say ...?" before answering
HISTORY_TURNS = 6       # last N lines of the dialogue sent to the LLM (vLLM runs with a 3072-token context)
PROMPT_BANK = 12        # checked lines shown to the LLM each turn: the ones closest to what was just said
LLM_TIMEOUT = float(os.getenv("LELA_CONV_LLM_TIMEOUT", "60"))   # seconds per LLM call
MAX_TOKENS = 220        # the model's answer: English only, so short
MAX_TOKENS_KN = 420     # with LELA_CONV_KANNADA=llm: two Kannada sentences more (Kannada script takes more tokens)
# Who writes the Kannada AuTutA says after a model reply:
#   "llm" (default, for Qwen 3.5): the model writes the Kannada too; Sarvam only when it looks broken.
#   "sarvam": the model writes English only; Sarvam translates it (needs SARVAM_API_KEY). run_all.sh
#   sets this for Llama 3.1 8B (LELA_LLM_BACKEND=vllm), whose Kannada is broken.
CONV_KANNADA = os.getenv("LELA_CONV_KANNADA", "llm")
# vLLM refuses (HTTP 400) a prompt that with MAX_TOKENS overruns --max-model-len (3072 in start_vllm.sh).
# Llama 3 spends 1 to 3 tokens per Kannada letter, so the prompt is cut to fit a cautious estimate.
PROMPT_TOKENS = int(os.getenv("LELA_CONV_PROMPT_TOKENS", "2300"))


def estimate_tokens(text: str) -> int:
    kn = len(re.findall(r"[\u0C80-\u0CFF]", text or ""))
    return int(kn * 2.5 + (len(text or "") - kn) / 3.2) + 4   # 2.5: on the safe side for Kannada
MAX_REPLY_SENTENCES = 2
MAX_REPLY_WORDS = 16


# ---------------------------------------------------------------- scenarios

@dataclass(frozen=True)
class Scenario:
    id: str
    label: str
    setting: str        # for the LLM, in English
    role: str           # who AuTutA plays
    learner: str        # who the student plays
    opener_kn: str      # AuTutA's first line: hand-written
    opener_en: str


SCENARIOS = [
    Scenario("classroom", "Classroom",
             "the first day of a Kannada class in Bengaluru, before the teacher arrives",
             "a friendly classmate", "a new student in the class",
             "ನಮಸ್ಕಾರ! ಇವತ್ತು ಕನ್ನಡ ಕ್ಲಾಸ್ ಮೊದಲ ದಿನ. ನಿಮ್ಮ ಹೆಸರು ಏನು?",
             "Hello! Today is the first day of Kannada class. What is your name?"),
    Scenario("family", "Family",
             "meeting at the gate of the learner's house in a Bengaluru neighbourhood",
             "a friendly neighbour who wants to know about the learner's family",
             "the person who lives in the house",
             "ನಮಸ್ಕಾರ! ಹೇಗಿದ್ದೀರಾ? ಮನೇಲಿ ಎಲ್ಲಾ ಚೆನ್ನಾಗಿದ್ದಾರಾ?",
             "Hello! How are you? Is everyone at home well?"),
    Scenario("shopping", "Shopping",
             "a vegetable and fruit stall in a Bengaluru market",
             "the shopkeeper (prices in rupees, e.g. tomatoes 40 rupees a kilo)", "a customer",
             "ಬನ್ನಿ ಬನ್ನಿ! ಇವತ್ತು ತರಕಾರಿ ತುಂಬಾ ಫ್ರೆಶ್ ಆಗಿದೆ. ಏನ್ ಬೇಕು?",
             "Come in, come in! The vegetables are very fresh today. What do you need?"),
    Scenario("travel", "Travel",
             "hiring an auto rickshaw on a Bengaluru street",
             "the auto driver (asks where to go, talks about the meter, the fare and the traffic)",
             "a passenger",
             "ನಮಸ್ಕಾರ! ಆಟೋ ಬೇಕಾ? ಎಲ್ಲಿಗೆ ಹೋಗ್ಬೇಕು?",
             "Hello! Do you need an auto? Where do you need to go?"),
    Scenario("education", "Education",
             "the annual day function at a Bengaluru school",
             "another parent sitting in the next seat", "a parent or guest at the function",
             "ನಮಸ್ಕಾರ! ಇವತ್ತು ಸ್ಕೂಲ್ ಆನ್ಯುಯಲ್ ಡೇ. ನೀವು ಯಾರ ಜೊತೆ ಬಂದಿದ್ದೀರಾ?",
             "Hello! Today is the school annual day. Who have you come with?"),
    Scenario("religious", "Religious places",
             "the entrance of a temple in Bengaluru, near the flower and coconut stalls",
             "a friendly local devotee", "a visitor to the temple",
             "ನಮಸ್ಕಾರ! ದೇವಸ್ಥಾನಕ್ಕೆ ಮೊದಲ ಸಲ ಬರ್ತಿದ್ದೀರಾ?",
             "Hello! Is this your first time coming to the temple?"),
    Scenario("entertainment", "Entertainment",
             "two friends planning the weekend: a film, a cricket match or music",
             "a friend", "a friend",
             "ಹಾಯ್! ಈ ವೀಕೆಂಡ್ ಸಿನಿಮಾಗೆ ಹೋಗೋಣ್ವಾ? ನಿಮಗೆ ಯಾವ ಸಿನಿಮಾ ಇಷ್ಟ?",
             "Hi! Shall we go to a film this weekend? What kind of films do you like?"),
]
SCENARIOS_BY_ID = {s.id: s for s in SCENARIOS}

# What AuTutA asks to keep each scenario going (hand-written), in order: after the student's name,
# and whenever its reply is not itself a question, AuTutA adds the next one it has not asked yet.
# The LLM is also told these topics, so it steers back to them when the student wanders off.
SCENARIO_QUESTIONS = {
    "classroom": [("ನೀವು ಎಲ್ಲಿಂದ ಬಂದಿದ್ದೀರಾ?", "Where have you come from?"),
                  ("ನೀವು ಕನ್ನಡ ಯಾಕೆ ಕಲೀತಿದ್ದೀರಾ?", "Why are you learning Kannada?"),
                  ("ನೀವು ಏನು ಕೆಲಸ ಮಾಡ್ತೀರಾ?", "What work do you do?"),
                  ("ನಿಮ್ಮ ಹತ್ರ ಪುಸ್ತಕ ಇದೆಯಾ?", "Do you have the book?"),
                  ("ಕ್ಲಾಸ್ ಎಷ್ಟು ಗಂಟೆಗೆ ಶುರು ಆಗುತ್ತೆ?", "What time does the class start?")],
    "family": [("ನಿಮ್ಮ ಮನೇಲಿ ಎಷ್ಟು ಜನ ಇದ್ದೀರಾ?", "How many people are there in your home?"),
               ("ನಿಮಗೆ ಮಕ್ಕಳು ಇದ್ದಾರಾ?", "Do you have children?"),
               ("ನಿಮ್ಮ ಅಪ್ಪ ಅಮ್ಮ ಎಲ್ಲಿ ಇದ್ದಾರೆ?", "Where are your parents?"),
               ("ಇವತ್ತು ಮನೇಲಿ ಏನು ಅಡುಗೆ?", "What's cooking at home today?")],
    "shopping": [("ಟೊಮೇಟೊ ಬೇಕಾ? ಕೆಜಿಗೆ ನಲವತ್ತು ರೂಪಾಯಿ.", "Do you want tomatoes? Forty rupees a kilo."),
                 ("ಎಷ್ಟು ಬೇಕು?", "How much do you want?"),
                 ("ಇನ್ನೇನು ಬೇಕು?", "What else do you want?"),
                 ("ಒಟ್ಟು ನೂರು ರೂಪಾಯಿ ಆಯ್ತು.", "That's a hundred rupees in all.")],
    "travel": [("ಮೀಟರ್ ಹಾಕ್ತೀನಿ, ಸರಿನಾ?", "I'll put the meter on, okay?"),
               ("ಯಾವ ಕಡೆಯಿಂದ ಹೋಗೋಣ?", "Which way shall we go?"),
               ("ಇವತ್ತು ತುಂಬಾ ಟ್ರಾಫಿಕ್ ಇದೆ.", "There's a lot of traffic today."),
               ("ಇಲ್ಲೇ ನಿಲ್ಲಿಸ್ಲಾ?", "Shall I stop right here?")],
    "education": [("ನಿಮ್ಮ ಮಕ್ಕಳು ಯಾವ ಕ್ಲಾಸ್?", "Which class are your children in?"),
                  ("ಫಂಕ್ಷನ್ ಎಷ್ಟು ಗಂಟೆಗೆ ಶುರು?", "What time does the function start?"),
                  ("ಅವರು ಇವತ್ತು ಡ್ಯಾನ್ಸ್ ಮಾಡ್ತಾರಾ?", "Are they dancing today?"),
                  ("ಈ ಸ್ಕೂಲ್ ತುಂಬಾ ಚೆನ್ನಾಗಿದೆ.", "This school is very good.")],
    "religious": [("ನೀವು ಪೂಜೆಗೆ ಬಂದಿದ್ದೀರಾ?", "Have you come for the puja?"),
                  ("ಹೂವು, ತೆಂಗಿನಕಾಯಿ ಅಲ್ಲಿ ಸಿಗುತ್ತೆ.", "Flowers and coconuts are sold over there."),
                  ("ಚಪ್ಪಲಿ ಇಲ್ಲೇ ಬಿಡಿ.", "Leave your sandals here."),
                  ("ಪ್ರಸಾದ ತಗೊಳ್ಳಿ.", "Please take the prasada.")],
    "entertainment": [("ನಿಮಗೆ ಕನ್ನಡ ಸಿನಿಮಾ ಇಷ್ಟಾನಾ?", "Do you like Kannada films?"),
                      ("ಶನಿವಾರ ಹೋಗೋಣ್ವಾ, ಭಾನುವಾರ ಹೋಗೋಣ್ವಾ?", "Shall we go on Saturday or on Sunday?"),
                      ("ಟಿಕೆಟ್ ನಾನು ಬುಕ್ ಮಾಡ್ತೀನಿ.", "I'll book the tickets."),
                      ("ನಿಮಗೆ ಕ್ರಿಕೆಟ್ ಇಷ್ಟಾನಾ?", "Do you like cricket?")],
}
NICE_TO_MEET = ("ನಮಸ್ಕಾರ {name}! ನಿಮ್ಮನ್ನು ನೋಡಿ ತುಂಬಾ ಸಂತೋಷ ಆಯ್ತು.", "Hello {name}! Very happy to meet you.")
NICE_TO_MEET_NO_NAME = ("ನಮಸ್ಕಾರ! ನಿಮ್ಮನ್ನು ನೋಡಿ ತುಂಬಾ ಸಂತೋಷ ಆಯ್ತು.", "Hello! Very happy to meet you.")


# A greeting may come first: "ನಮಸ್ಕಾರ ನನ್ನ ಹೆಸರು ತೀರ್ಥಂಕರ್".
_GREETING = r"(?:(?:ನಮಸ್ಕಾರ|ನಮಸ್ತೆ|ಹಾಯ್|ಹಲೋ)[\s.,!]*)?"
_MY_NAME = re.compile(r"^\s*" + _GREETING + r"(ನನ್ನ|ನನ್|ನಂ|ನನ)\s*(ಹೆಸರು|ಹೆಸ್ರು|ಹೆಸರ್|ಹೆಸರೂ)\s+(.+)$")
_MY_NAME_ROMAN = re.compile(r"^\s*(?:(?:namaskara|namaste|hi|hello)[\s.,!]*)?(nanna|nan|nana)\s+(hesaru|hesru|hesar)\s+(.+)$", re.I)
_NAME_TAIL = re.compile(r"\s*(ಅಂತ|ಅಂತಾ|ಆಗಿದೆ|ಇದೆ)?[\s.,!?]*$")


def name_from(text: str) -> Optional[tuple[str, str]]:
    """'ನನ್ನ ಹೆಸರು ತೀರ್ಥಂಕರ' -> ('ತೀರ್ಥಂಕರ', 'Tīrthankara'): the name, as said and in English letters."""
    m = _MY_NAME.match(text or "")
    if m:
        name = _NAME_TAIL.sub("", m.group(3)).strip(" .,!?")
        words = name.split()
        if 1 <= len(words) <= 3:
            return name, transliterate(name)
        return None
    m = _MY_NAME_ROMAN.match(text or "")
    if m and 1 <= len(m.group(3).split()) <= 3:
        name = m.group(3).strip(" .,!?")
        return "", name[:1].upper() + name[1:]
    return None


# ---------------------------------------------------------------- AuTutA's own lines (hand-written)

NOT_HEARD = ("ಕ್ಷಮಿಸಿ, ಕೇಳಿಸ್ಲಿಲ್ಲ. ಇನ್ನೊಂದ್ಸಲ ಹೇಳಿ.", "Sorry, I couldn't hear that. Please say it once more.")
UNCLEAR = ("ಕ್ಷಮಿಸಿ, ನನಗೆ ಅರ್ಥ ಆಗ್ಲಿಲ್ಲ. ಇನ್ನೊಂದ್ಸಲ ಹೇಳ್ತೀರಾ?", "Sorry, I didn't understand. Could you say it once more?")
CHECK = ("{meant} ಅಂತ ಹೇಳಿದ್ರಾ?", "Did you mean: \"{meant_en}\"?")
CONFIRMED = ("ಓಹ್, ಸರಿ.", "Oh, okay.")
DENIED = ("ಸರಿ. ಇನ್ನೊಂದ್ಸಲ ನಿಧಾನವಾಗಿ ಹೇಳಿ.", "Okay. Please say it again, slowly.")
FALLBACK = ("ಸರಿ. ಇನ್ನೂ ಸ್ವಲ್ಪ ಹೇಳಿ.", "Okay. Tell me a little more.")
# When nothing better is left, AuTutA keeps the talk going with one of these, never the same twice in a row.
KEEP_GOING = [FALLBACK, ("ಓಹ್, ಹೌದಾ? ಆಮೇಲೆ?", "Oh, really? And then?"), ("ಚೆನ್ನಾಗಿದೆ! ಇನ್ನೇನು?", "Nice! What else?"),
              ("ಹೌದಾ? ನಿಮಗೆ ಇಷ್ಟಾನಾ?", "Really? Do you like it?")]
BYE = ("ಮತ್ತೆ ಸಿಗೋಣ!", "See you again!")
TIP_UNCLEAR = "Tip: speak a little slower, or type your sentence below."


# ---------------------------------------------------------------- text helpers

_KN_KEEP = re.compile(r"[^\u0C80-\u0CFF\u200C\u200D\s.,!?]")   # ZWNJ / ZWJ are part of Kannada spelling


# Numbers as words, so the voice can say them (clean_kn drops digits): "ಬೆಳಿಗ್ಗೆ 9 ಗಂಟೆಗೆ" lost its 9.
_ONES_KN = ["ಸೊನ್ನೆ", "ಒಂದು", "ಎರಡು", "ಮೂರು", "ನಾಲ್ಕು", "ಐದು", "ಆರು", "ಏಳು", "ಎಂಟು", "ಒಂಬತ್ತು", "ಹತ್ತು",
            "ಹನ್ನೊಂದು", "ಹನ್ನೆರಡು", "ಹದಿಮೂರು", "ಹದಿನಾಲ್ಕು", "ಹದಿನೈದು", "ಹದಿನಾರು", "ಹದಿನೇಳು", "ಹದಿನೆಂಟು",
            "ಹತ್ತೊಂಬತ್ತು"]
_TENS_KN = {2: "ಇಪ್ಪತ್ತು", 3: "ಮೂವತ್ತು", 4: "ನಲವತ್ತು", 5: "ಐವತ್ತು", 6: "ಅರವತ್ತು", 7: "ಎಪ್ಪತ್ತು", 8: "ಎಂಬತ್ತು", 9: "ತೊಂಬತ್ತು"}
_HUNDREDS_KN = {1: "ನೂರು", 2: "ಇನ್ನೂರು", 3: "ಮುನ್ನೂರು", 4: "ನಾನೂರು", 5: "ಐನೂರು", 6: "ಆರುನೂರು", 7: "ಏಳುನೂರು",
                8: "ಎಂಟುನೂರು", 9: "ಒಂಬೈನೂರು"}
_VOWEL_SIGN = {"ಒ": "ೊ", "ಎ": "ೆ", "ಐ": "ೈ", "ಆ": "ಾ", "ಏ": "ೇ"}
_KN_DIGITS = str.maketrans("೦೧೨೩೪೫೬೭೮೯", "0123456789")


def _join_kn(stem_word: str, rest: str) -> str:
    """ಇಪ್ಪತ್ತು + ಐದು -> ಇಪ್ಪತ್ತೈದು, ಇಪ್ಪತ್ತು + ಮೂರು -> ಇಪ್ಪತ್ತಮೂರು (the final ು joins the next word)."""
    stem = stem_word[:-1]
    if rest[0] in _VOWEL_SIGN:
        return stem + _VOWEL_SIGN[rest[0]] + rest[1:]
    return stem + rest


def number_kn(n: int) -> str:
    """0-9999 as spoken Kannada words; "" for other numbers."""
    if n < 20:
        return _ONES_KN[n] if n >= 0 else ""
    if n < 100:
        tens, ones = divmod(n, 10)
        return _TENS_KN[tens] if not ones else _join_kn(_TENS_KN[tens], _ONES_KN[ones])
    if n < 1000:
        h, rest = divmod(n, 100)
        return _HUNDREDS_KN[h] if not rest else f"{_HUNDREDS_KN[h][:-1]} {number_kn(rest)}"   # ಇನ್ನೂರ ಐವತ್ತು
    if n < 10000:
        th, rest = divmod(n, 1000)
        head = "ಸಾವಿರ" if th == 1 else f"{_ONES_KN[th]} ಸಾವಿರ"
        return head if not rest else f"{head}ದ {number_kn(rest)}"
    return ""


def _time_kn(m: re.Match) -> str:
    """9:30 -> ಒಂಬತ್ತೂವರೆ (nine and a half, as people say it), 9:00 -> ಒಂಬತ್ತು, 9:15 -> ಒಂಬತ್ತು ಹದಿನೈದು."""
    h, mins = int(m.group(1)), int(m.group(2))
    if not 0 < h <= 24 or mins >= 60:
        return m.group(0)
    hour = number_kn(h)
    if mins == 0:
        return hour
    if mins == 30 and hour.endswith("ು"):
        return hour[:-1] + "ೂವರೆ"
    return f"{hour} {number_kn(mins)}"


def numbers_to_kannada(text: str) -> str:
    """Digits (ASCII or Kannada) as Kannada words: numbers up to 9999 and clock times. Kannada letters
    count as word characters, so no \\b here: "9:30ಕ್ಕೆ" -> "ಒಂಬತ್ತೂವರೆಕ್ಕೆ"."""
    text = (text or "").translate(_KN_DIGITS)
    text = re.sub(r"(?<![\d:])(\d{1,2}):(\d{2})(?![\d:])", _time_kn, text)
    text = re.sub(r"(?<=\d),(?=\d{3})", "", text)   # 1,500
    return re.sub(r"\d+", lambda m: (number_kn(int(m.group(0))) or m.group(0)) if len(m.group(0)) <= 4 else m.group(0), text)


def clean_kn(text: str) -> str:
    """Only what the Kannada voice should read: Kannada script and . , ! ? (numbers as words first)."""
    text = numbers_to_kannada(unicodedata.normalize("NFC", text or ""))
    text = re.sub(r"\s+", " ", _KN_KEEP.sub(" ", text))
    return re.sub(r"\s+([.,!?])", r"\1", text).strip(" ,")


def clean_en(text: str) -> str:
    """English for the screen: no Kannada script, and no "(roman)" glosses."""
    text = re.sub(r"[ಀ-೿]+", " ", text or "")
    text = re.sub(r"\(\s*\)", " ", text)
    text = re.sub(r"\s+([.,!?])", r"\1", re.sub(r"\s+", " ", text))
    return text.strip(" ,")


def shorten(kn: str, max_sentences: int = MAX_REPLY_SENTENCES, max_words: int = MAX_REPLY_WORDS) -> str:
    """At most max_sentences sentences and about max_words words: AuTutA keeps it simple."""
    parts = re.findall(r"[^.!?]+[.!?]?", kn)
    out, words = [], 0
    for p in (p.strip() for p in parts):
        if not p:
            continue
        n = len(p.split())
        if out and (len(out) >= max_sentences or words + n > max_words):
            break
        out.append(p)
        words += n
    return " ".join(out)


def sound_key(text: str) -> str:
    """'ಮತ್ತೆ ಸಿಗೋಣ' and 'Matte sigona' -> 'matesigona': English letters, no marks, doubles folded."""
    roman = transliterate(text, ascii_only=True) if has_kannada(text) else (text or "")
    roman = unicodedata.normalize("NFKD", roman.lower())
    letters = re.sub(r"[^a-z]", "", roman)
    letters = letters.replace("ee", "i").replace("oo", "u").replace("aa", "a")
    return re.sub(r"(.)\1+", r"\1", letters)


def word_keys(text: str) -> list[str]:
    return [k for k in (sound_key(w) for w in re.split(r"[\s.,!?।]+", text or "")) if k]


# Ways to say goodbye, by sound: ಮತ್ತೆ ಸಿಗೋಣ (see you again), ಸಿಗೋಣ, ಹೋಗಿ ಬರ್ತೀನಿ / ಬರ್ತೀನಿ
# (I'll go and come back), ನಾಳೆ ಸಿಗೋಣ, bye, goodbye, see you.
# "ಸಿಗೋಣ" alone counts only in a short line that asks nothing ("ಎಲ್ಲಿ ಸಿಗೋಣ?" plans a meeting).
_BYE_IN = ("matesig", "matesik", "nalesig", "hogibar", "hogbar", "goodbye", "gudbai", "seeyou", "byebye", "baibai")
_BYE_WORDS = {"bye", "bai", "byee"}
_MEET = ("sigona", "sigana", "sigoma")
_ASKS = {"eli", "yavaga", "yava", "eshtu", "yake", "hege", "where", "when", "what"}


def is_goodbye(text: str) -> bool:
    key, keys = sound_key(text), word_keys(text)
    if any(p in key for p in _BYE_IN) or any(k in _BYE_WORDS for k in keys):
        return True
    return (any(m in key for m in _MEET) and len(keys) <= 3 and "?" not in text
            and not any(k in _ASKS for k in keys))


_YES = {"haudu", "havdu", "houdu", "hau", "hav", "hu", "hum", "hm", "ha", "han", "ade", "adu", "sari", "yes", "yeah",
        "ya", "yep", "ok", "okay", "oke", "correct", "right", "exactly"}
_NO = {"ila", "illa", "ala", "alla", "no", "nope", "not", "nahi", "beda", "wrong", "nah"}


def yes_or_no(text: str) -> Optional[str]:
    """"yes" / "no" for a short answer to "Did you say ...?", else None (the student said something new)."""
    keys = word_keys(text)
    if not keys or len(keys) > 4:
        return None
    if any(k in _NO for k in keys):
        return "no"
    if any(k in _YES for k in keys):
        return "yes"
    return None


def same_meaning_words(said: str, better: str) -> bool:
    """True when the student's line and AuTutA's corrected version sound the same (no recast to show)."""
    return sound_key(said) == sound_key(better)


# ---------------------------------------------------------------- checked Kannada (from the lessons)
# Each scenario's checked lines (what AuTutA can say without Sarvam), the checked sentences a
# "Better:" line can show, and the lessons' words (CheckedKannada.ok, to check other Kannada).

# Which lesson tracks give each scenario its checked lines (education and entertainment have no
# lessons yet: they borrow from the nearest ones).
BANK_TRACKS = {"classroom": ("classroom",), "family": ("family",), "shopping": ("shopping",),
               "travel": ("travel",), "education": ("classroom", "family"), "religious": ("religious", "travel"),
               "entertainment": ("family", "travel", "basics")}
BANK_SIZE = 60
# Everyday replies for any scenario (hand-written), added to the lesson lines AuTutA can pick from.
GENERAL_LINES = [
    ("ನಿಮ್ಮನ್ನು ನೋಡಿ ತುಂಬಾ ಸಂತೋಷ ಆಯ್ತು.", "I'm very happy to meet you."),
    ("ನೀವು ಎಲ್ಲಿಂದ ಬಂದಿದ್ದೀರಾ?", "Where have you come from?"),
    ("ನೀವು ಎಲ್ಲಿ ಇರ್ತೀರಾ?", "Where do you live?"),
    ("ನೀವು ಏನು ಕೆಲಸ ಮಾಡ್ತೀರಾ?", "What work do you do?"),
    ("ನಿಮಗೆ ಏನು ಇಷ್ಟ?", "What do you like?"),
    ("ಹೌದಾ? ತುಂಬಾ ಚೆನ್ನಾಗಿದೆ!", "Really? That's very nice!"),
    ("ನನಗೂ ಇಷ್ಟ.", "I like it too."),
    ("ನಿಮಗೆ ಕನ್ನಡ ಚೆನ್ನಾಗಿ ಬರುತ್ತೆ!", "You speak Kannada well!"),
    ("ನಿಧಾನವಾಗಿ ಹೇಳಿ, ಪರವಾಗಿಲ್ಲ.", "Say it slowly, no problem."),
    ("ಸರಿ, ಆಮೇಲೆ ಏನು ಮಾಡ್ತೀರಾ?", "Okay, what will you do after that?"),
]
BANK_MAX_WORDS = 9


def _sentences(text: str) -> list[str]:
    return [x.strip() for x in re.findall(r"[^.!?]+[.!?]*", text or "") if x.strip(" .!?")]


_TEACHING_KN = re.compile(r"(ಎಂದು|ಅಂತ ಹೇಳಿ|ಅಂತ ಕೇಳಿ|ಲೆಲಾ|ಈಗ ನೀವು|ನನ್ನನ್ನು ಕೇಳಿ|ಪಾಠ)")
_TEACHING_EN = re.compile(r"^(say|ask|tell|now|reply|answer|repeat|well done|very good|good|great|excellent)\b", re.I)


def bank_pairs(tutor_kn: str, tutor_en: str) -> list[tuple[str, str]]:
    """A lesson line cut into (Kannada sentence, its English): sentence i of the Kannada goes with
    sentence i of the English (the English goes on with the instruction for the student). Teaching
    lines ("say ...", "well done") are left out: AuTutA is in a conversation, not a lesson."""
    kn, en = _sentences(clean_kn(tutor_kn)), _sentences(tutor_en)
    out = []
    for i, k in enumerate(kn[:len(en)]):
        if len(k.split()) <= BANK_MAX_WORDS and not _TEACHING_KN.search(k) and not _TEACHING_EN.match(en[i]):
            out.append((k, en[i]))
    return out


def _strings_kn(obj, out: list) -> None:
    """Every Kannada string in a lesson file (tutor lines, model answers, hints, variants)."""
    if isinstance(obj, str):
        if has_kannada(obj):
            out.append(obj)
    elif isinstance(obj, list):
        for x in obj:
            _strings_kn(x, out)
    elif isinstance(obj, dict):
        for x in obj.values():
            _strings_kn(x, out)


def strict_key(word: str) -> str:
    """Exact spelling in English letters, lower case (ನಾಳ 'nāḷa' and ನಾಳೆ 'nāḷe' differ; so do ಸಲ and ಸಲ್ಲ)."""
    return re.sub(r"[^a-zāīūēōṭḍṇḷḻṛ]", "", unicodedata.normalize("NFC", transliterate(word).lower()))


def strict_keys(text: str) -> list[str]:
    return [k for k in (strict_key(w) for w in re.split(r"[\s.,!?।]+", clean_kn(text))) if k]


class CheckedKannada:
    """The words of LeLa's hand-checked lessons (by sound), and each scenario's checked lines."""

    WORD_SIM = 0.90      # a long word (FUZZY_MIN+ letters) this close to a lesson word counts as checked
    FUZZY_MIN = 6
    MIN_RATIO = 0.70     # share of checked words a line needs
    STEM_MIN = 4         # "ಬೆಂಗಳೂರಿಗೆ" passes on "ಬೆಂಗಳೂರು": a checked stem of 4+ letters ...
    SUFFIX_MAX = 4       # ... plus an ending of at most 4 letters (6 after a stem of LONG_STEM+ letters:
    LONG_STEM = 6        # verb forms like ಮಾಡ್ಕೊಳ್ತೀನಿ, ಸ್ನೇಹಿತರಾಗಿ)

    def __init__(self, lessons: list[dict] = (), extra_lines: list[str] = ()):
        texts: list[str] = list(extra_lines)
        self.bank: dict[str, list[tuple[str, str]]] = {}
        phrases: set = set()
        for lesson in lessons:
            _strings_kn(lesson, texts)
            track = lesson.get("track") or "basics"
            for step in lesson.get("steps", []):
                for st in [step] + [v for v in step.get("variants") or [] if isinstance(v, dict)]:
                    for kn, en in bank_pairs(st.get("tutor_kn", ""), st.get("tutor_en", "")):
                        lines = self.bank.setdefault(track, [])
                        if kn not in (k for k, _ in lines):
                            lines.append((kn, en))
                    # Checked sentences a learner says (or hears): what a "Better:" line can be.
                    for kn in _sentences(clean_kn(st.get("tutor_kn", ""))) + [clean_kn(x) for x in st.get("expected_kn") or []]:
                        if kn and len(kn.split()) <= BANK_MAX_WORDS and not _TEACHING_KN.search(kn):
                            phrases.add(kn.rstrip(" ,"))
        self.phrases = sorted(phrases)
        self.words = {k for t in texts for k in strict_keys(t)}
        self.sound_words = {k for t in texts for k in word_keys(clean_kn(t))}   # forgiving: for "is it clear?"
        self.by_len: dict[int, list[str]] = {}
        for k in self.words:
            self.by_len.setdefault(len(k), []).append(k)

    @classmethod
    def from_dir(cls, lesson_dir: str, extra_lines: list[str] = ()) -> "CheckedKannada":
        lessons = []
        for name in sorted(os.listdir(lesson_dir)) if os.path.isdir(lesson_dir) else []:
            if name.endswith(".json"):
                try:
                    with open(os.path.join(lesson_dir, name), encoding="utf-8") as f:
                        lesson = json.load(f)
                    lesson.setdefault("track", name.split("_", 1)[0])
                    lessons.append(lesson)
                except (OSError, ValueError) as e:
                    print(f"[Conv] skipped {name}: {e}")
        return cls(lessons, extra_lines)

    def known(self, key: str, extra: set) -> bool:
        if key in self.words or key in extra:
            return True
        # The student's own words (their name, as the speech model spelt it, maybe cut short):
        # also with an ending, or a letter or two different ("ತೀರ್ಥಂಕರ" after "ತೀರ್ಥಂಕ").
        for w in extra:
            if len(w) >= self.STEM_MIN and (key.startswith(w) or w.startswith(key)) and abs(len(key) - len(w)) <= self.SUFFIX_MAX:
                return True
            if len(key) >= self.STEM_MIN and SequenceMatcher(None, key, w).ratio() >= 0.8:
                return True
        for n in range(self.STEM_MIN, len(key)):
            limit = self.SUFFIX_MAX + (2 if n >= self.LONG_STEM else 0)
            if len(key) - n <= limit and key[:n] in self.words:
                return True
        if len(key) < self.FUZZY_MIN:
            return False
        for n in range(max(1, len(key) - 2), len(key) + 3):
            for w in self.by_len.get(n, ()):
                if SequenceMatcher(None, key, w).ratio() >= self.WORD_SIM:
                    return True
        return False

    def unknown_words(self, kn: str, also_ok: str = "") -> list[str]:
        extra = set(strict_keys(also_ok)) | set(word_keys(also_ok))   # the student's own words (a name) are fine
        return [w for w in re.split(r"[\s.,!?]+", clean_kn(kn)) if w and not self.known(strict_key(w), extra)]

    def ok(self, kn: str, also_ok: str = "") -> bool:
        """True when the line is mostly checked words: at most 2 new words, and 70% checked."""
        n = len([w for w in re.split(r"[\s.,!?]+", kn or "") if w])
        if not n or not self.words:
            return bool(n)
        bad = len(self.unknown_words(kn, also_ok))
        return bad <= 2 and (n - bad) / n >= self.MIN_RATIO

    def lines_for(self, scenario_id: str) -> list[tuple[str, str]]:
        out: list[tuple[str, str]] = []
        tracks = BANK_TRACKS.get(scenario_id, (scenario_id,))
        per = max(1, BANK_SIZE // len(tracks))
        for t in tracks:
            out += [kv for kv in self.bank.get(t, []) if kv[0] not in (k for k, _ in out)][:per]
        return out[:BANK_SIZE] + GENERAL_LINES


# Everyday words beyond the lessons that AuTutA may use (hand-written; add to this list as needed).
CORE_WORDS = """
ನಮಸ್ಕಾರ ಚೆನ್ನಾಗಿದ್ದೀರಾ ಚೆನ್ನಾಗಿದ್ದೀನಿ ಹೇಗಿದ್ದೀರಾ ಹೌದು ಇಲ್ಲ ಅಲ್ಲ ಸರಿ ಆಯ್ತು ಗೊತ್ತು ಗೊತ್ತಿಲ್ಲ ಗೊತ್ತಾ ತುಂಬಾ ಸಂತೋಷ
ಧನ್ಯವಾದ ಥ್ಯಾಂಕ್ಸ್ ಬೇಕು ಬೇಡ ಬೇಕಾ ಏನು ಏನ್ ಯಾಕೆ ಎಲ್ಲಿ ಯಾವಾಗ ಹೇಗೆ ಎಷ್ಟು ಯಾರು ಯಾವುದು ಯಾವ ಇದು ಅದು ಇಲ್ಲಿ ಅಲ್ಲಿ
ಈಗ ಆಮೇಲೆ ನಾಳೆ ನಿನ್ನೆ ಇವತ್ತು ಬೆಳಿಗ್ಗೆ ಮಧ್ಯಾಹ್ನ ಸಂಜೆ ರಾತ್ರಿ ಮನೆ ಊರು ಕೆಲಸ ಊಟ ಕಾಫಿ ಟೀ ನೀರು ದುಡ್ಡು
ಮಾಡ್ತೀರಾ ಮಾಡ್ತೀನಿ ಮಾಡಿ ಮಾಡೋಣ ಹೋಗೋಣ ಹೋಗೋಣ್ವಾ ಬನ್ನಿ ಬರ್ತೀರಾ ಬರ್ತೀನಿ ಹೋಗ್ತೀರಾ ಹೋಗ್ತೀನಿ ನೋಡೋಣ
ಇಷ್ಟ ಇಷ್ಟಾನಾ ಇದೆ ಇದೆಯಾ ಇಲ್ವಾ ಆಗುತ್ತೆ ಆಗಲ್ಲ ಒಳ್ಳೆಯದು ಚೆನ್ನಾಗಿದೆ ಕೇಳಿ ಹೇಳಿ ನೋಡಿ ಕೂತ್ಕೊಳ್ಳಿ ತಗೊಳ್ಳಿ ಕೊಡಿ
ಸ್ವಲ್ಪ ಜಾಸ್ತಿ ಕಮ್ಮಿ ಹೊಸ ದೊಡ್ಡ ಚಿಕ್ಕ ಎಲ್ಲಾ ಏನಾದ್ರೂ ನಿಮಗೆ ನನಗೆ ನಮಗೆ ಅವರು ನಿಮ್ಮ ನನ್ನ ನಮ್ಮ ಅವರ
ಮಕ್ಕಳು ಅಪ್ಪ ಅಮ್ಮ ಸ್ನೇಹಿತರು ಸಿನಿಮಾ ಹಾಡು ಕ್ರಿಕೆಟ್ ಮ್ಯಾಚ್ ಟಿಕೆಟ್ ಶಾಲೆ ಸ್ಕೂಲ್ ಕಾಲೇಜು ಟೀಚರ್ ಕ್ಲಾಸ್
ದೇವಸ್ಥಾನ ಪೂಜೆ ಹೂವು ತೆಂಗಿನಕಾಯಿ ಪ್ರಸಾದ ಬಸ್ ಆಟೋ ಮೆಟ್ರೋ ಸ್ಟೇಷನ್ ಟ್ರಾಫಿಕ್ ಮೀಟರ್ ಬೆಂಗಳೂರು ವೀಕೆಂಡ್
ಶನಿವಾರ ಭಾನುವಾರ ಫಂಕ್ಷನ್ ಡ್ಯಾನ್ಸ್ ಓಹ್ ಹಾಯ್
ಸಾಫ್ಟ್‌ವೇರ್ ಇಂಜಿನಿಯರ್ ಡಾಕ್ಟರ್ ಆಫೀಸ್ ಕಂಪನಿ ಬ್ಯಾಂಕ್ ಮ್ಯಾನೇಜರ್ ಸ್ಟೂಡೆಂಟ್ ಕಾಲೇಜ್ ಫೋನ್ ಕಾರ್ ಬೈಕ್ ಐಟಿ
ಎಂದರೆ ಅಂದರೆ ಅಂದ್ರೆ ವ್ಯಕ್ತಿ ಹಲೋ ನೆಚ್ಚಿನ ಊರು ದೇಶ ಭಾಷೆ ಇಂಗ್ಲಿಷ್ ಹಿಂದಿ ಬಂಗಾಳಿ
ಕೋಲ್ಕತ್ತಾ ಮುಂಬೈ ದೆಹಲಿ ಚೆನ್ನೈ ಮೈಸೂರು ಜಯನಗರ ಮಲ್ಲೇಶ್ವರಂ ಇಂದಿರಾನಗರ ಕೋರಮಂಗಲ ವೈಟ್‌ಫೀಲ್ಡ್
"""


def default_checked(lesson_dir: str) -> CheckedKannada:
    """The lessons' words + CORE_WORDS + AuTutA's own hand-written lines."""
    own = [CORE_WORDS, NICE_TO_MEET[0], NICE_TO_MEET_NO_NAME[0]] + [k for k, _ in GENERAL_LINES] + \
          [k for qs in SCENARIO_QUESTIONS.values() for k, _ in qs] + [NOT_HEARD[0], UNCLEAR[0], CHECK[0], CONFIRMED[0], DENIED[0], BYE[0]] + [k for k, _ in KEEP_GOING]
    return CheckedKannada.from_dir(lesson_dir, own + [s.opener_kn for s in SCENARIOS])


_STOP_EN = set("""a an the is are am was were be to of and or in on at for with you your i me my we our it this that
do does did have has what how where when who which there here please okay ok yes no not so too very really just""".split())


def _en_sentences(text: str) -> list[str]:
    return [s.strip() for s in re.findall(r"[^.!?]+[.!?]*", text or "") if s.strip(" .!?")]


def _en_questions(text: str) -> list[str]:
    return [s for s in _en_sentences(text) if s.endswith("?")]


def _en_norm(text: str) -> str:
    return " ".join(re.sub(r"[^a-z ]+", " ", (text or "").lower().replace("'", "")).split())


def same_question(a: str, b: str) -> bool:
    """Two English questions that ask the same thing: 'Where have you come from?' and
    'Where did you come from?' (wording close enough), not 'Where is your house?'."""
    a, b = _en_norm(a), _en_norm(b)
    return bool(a and b) and (a == b or SequenceMatcher(None, a, b).ratio() >= 0.8)


def en_words(text: str) -> set:
    return {w for w in re.findall(r"[a-z]+", (text or "").lower()) if w not in _STOP_EN and len(w) > 2}


def kn_overlap(a: str, b: str) -> int:
    ka, kb = set(word_keys(a)), set(word_keys(b))
    return len(ka & kb)


def similarity(a: str, b: str) -> float:
    return SequenceMatcher(None, sound_key(a), sound_key(b)).ratio()


def word_sim(a: str, b: str) -> float:
    return SequenceMatcher(None, sound_key(a), sound_key(b)).ratio()


def fixed_version(said: str, phrases: list[str], word_min: float = 0.7) -> Optional[str]:
    """The checked lesson sentence that is the student's own sentence with small slips fixed:
    the same number of words, each word sounding like theirs (so a name or a different word never
    turns into a "correction"), and not already the same. None if there is no such sentence."""
    words = [w for w in re.split(r"[\s.,!?]+", said or "") if w]
    if not words:
        return None
    best, best_sim = None, 0.0
    for ph in phrases:
        pw = [w for w in re.split(r"[\s.,!?]+", ph) if w]
        if len(pw) != len(words):
            continue
        sims = [word_sim(a, b) for a, b in zip(words, pw)]
        if min(sims) < word_min:
            continue
        sim = sum(sims) / len(sims)
        if sim > best_sim:
            best, best_sim = ph, sim
    if best is None or sound_key(best) == sound_key(said):
        return None
    return best


# ---------------------------------------------------------------- the LLM

SYSTEM_PROMPT = """You are {name}, the friendly avatar of AuTut, a Kannada tutor, in a short spoken conversation with a beginner learner of Kannada (first language English).

Scenario: {setting}. You play {role}. The learner is {learner}.{name_line}
Talk about these topics, in this order: {topics}. If the learner talks about something else, answer it in a few words and come back to the next topic. Never start a new topic of your own.{progress}

The learner speaks Kannada. You get it from speech recognition, written in English letters, and it may be broken or wrong.
You can only answer with one of these checked Kannada lines (in English letters, with their meaning):
{bank}

Answer in JSON:
- status: "clear" if you understand what the learner means (even with mistakes), "guess" if you are not sure, "unclear" if you cannot tell at all. Speech recognition often produces words that make no sense together: then say "guess" or "unclear", never invent a meaning.
- meant_en: what the learner meant, in plain English.
- reply_en: what you would like to say back, in plain English (not Kannada in English letters, numbers as words): one short sentence, usually an easy question that keeps the conversation going. Stay in your role.
- pick: the number of the checked line that is the best reply (closest in meaning to reply_en), or -1 if none fits."""

# Added to SYSTEM_PROMPT with LELA_CONV_KANNADA=llm.
KANNADA_FIELDS = """
- meant_kn: meant_en as a short, correct Kannada sentence, in Kannada script.
- reply_kn: reply_en in simple, natural spoken Kannada (as people in Bengaluru say it), in Kannada script (ಕನ್ನಡ ಲಿಪಿ), never in English letters. Use easy words a beginner knows. Write numbers and times as Kannada words (ಒಂಬತ್ತು ಗಂಟೆ), never as digits."""

# By default the model works only in English letters: Llama 3.1 8B writes broken Kannada, and long Kannada
# prompts make it overflow in float16 on the 2080 Ti ("!!!!!!" or random words). The Kannada that
# AuTutA says is a Sarvam translation of reply_en, or the checked lesson line the model picked.
RESPONSE_SCHEMA = {
    "type": "object",
    "properties": {
        "status": {"type": "string", "enum": ["clear", "guess", "unclear"]},
        "meant_en": {"type": "string"},   # no maxLength: vLLM's guided decoding compiles it into a huge
        "reply_en": {"type": "string"},   # automaton, and the first request times out
        "pick": {"type": "integer"},
    },
    "required": ["status", "meant_en", "reply_en", "pick"],
}
# LELA_CONV_KANNADA=llm: the same, plus the model's own Kannada (after the English, so it translates its own reply).
RESPONSE_SCHEMA_KN = {
    "type": "object",
    "properties": {
        "status": RESPONSE_SCHEMA["properties"]["status"],
        "meant_en": {"type": "string"},
        "meant_kn": {"type": "string"},
        "reply_en": {"type": "string"},
        "reply_kn": {"type": "string"},
        "pick": {"type": "integer"},
    },
    "required": ["status", "meant_en", "meant_kn", "reply_en", "reply_kn", "pick"],
}

LLM = Callable[..., Awaitable[str]]             # (messages, temperature) -> the model's text (JSON)
Translate = Callable[[str], Awaitable[str]]     # English -> Kannada (Sarvam)


def parse_reply(raw: str) -> Optional[dict]:
    """The model's JSON, cleaned (English only). None if unusable."""
    try:
        m = re.search(r"\{.*\}", raw or "", re.S)
        data = json.loads(m.group(0) if m else raw)
    except (ValueError, TypeError):
        return None
    if not isinstance(data, dict):
        return None
    status = data.get("status") if data.get("status") in ("clear", "guess", "unclear") else "clear"
    try:
        pick = int(data.get("pick", data.get("bank_pick", -1)))
    except (TypeError, ValueError):
        pick = -1
    out = {"status": status, "meant_en": clean_en(str(data.get("meant_en") or "")),
           "reply_en": clean_en(str(data.get("reply_en") or "")), "pick": pick}
    for key in ("meant_kn", "reply_kn"):   # only with LELA_CONV_KANNADA=llm; "" when missing or broken
        if key in data:
            out[key] = model_kannada(str(data.get(key) or ""))
            out[key + "_raw"] = str(data.get(key) or "")[:200]   # for the log when it isn't used
    if not plain_english(out["meant_en"]) or not plain_english(out["reply_en"]):
        return None   # "loglex;,jargs, ggs" or "HIRTOMÉIRTÉIRTÉ": the model broke down
    if status != "unclear" and not (out["reply_en"] or pick >= 0):
        return None
    return out


def plain_english(text: str) -> bool:
    """False for model garbage: words with odd letters or inner punctuation, or very long 'words'."""
    words = (text or "").split()
    if not words:
        return True
    # Latin letters, also with marks: the model writes Kannada names romanised ("Tīrthānkara").
    letter = "A-Za-z0-9\u00C0-\u024F\u1E00-\u1EFF"
    if any(len(w) > 20 or re.search(rf"[^\x00-\x7f{letter[9:]}’‘“”—–]", w) for w in words):
        return False
    ok = [w for w in words if re.fullmatch(rf"[\"'(“‘]?[{letter}][{letter}'’-]{{0,17}}[.,!?;:)\"'”’]*", w)]
    return len(ok) >= 0.85 * len(words)


def model_kannada(text: str) -> str:
    """The model's own Kannada, shortened, or "" when it doesn't look like Kannada: mostly other
    letters (English, romanised Kannada), or a sign repeated many times (a model breaking down)."""
    text = unicodedata.normalize("NFC", text or "").strip()
    letters = [ch for ch in text if ch.isalpha() or "\u0C80" <= ch <= "\u0CFF"]
    if not letters or re.search(r"(.)\1{5,}", text):
        return ""
    if sum("\u0C80" <= ch <= "\u0CFF" for ch in letters) < 0.9 * len(letters):
        return ""
    # One sentence more than a Sarvam reply: the model's Kannada matches its English sentence by
    # sentence, and cutting its closing question made AuTutA add the same question again.
    return shorten(clean_kn(text), MAX_REPLY_SENTENCES + 1, MAX_REPLY_WORDS + 8)


def degenerate(raw: str) -> bool:
    """'!!!!!!!!' and the like: no JSON, or one character repeated over most of the answer."""
    raw = (raw or "").strip()
    if "{" not in raw:
        return True
    return bool(re.search(r"(.)\1{30,}", raw))


def roman(text: str) -> str:
    return transliterate(text) if has_kannada(text) else (text or "")


def user_message(text: str, doubtful: bool = False, script: bool = False) -> str:
    """script=True (LELA_CONV_KANNADA=llm): the Kannada as heard, then in English letters."""
    note = " (most of these words are not clear Kannada: if you are not sure what they mean, use status \"guess\")"
    said = f'"{text}" ({roman(text)})' if script and has_kannada(text) else f'"{roman(text)}"'
    return f"The learner said: {said}" + (note if doubtful else "")


def tutor_message(kn: str, en: str, script: bool = False) -> str:
    said = {"you_said": kn, "in_english_letters": roman(kn)} if script else {"you_said": roman(kn)}
    return json.dumps({**said, "meaning": en}, ensure_ascii=False)


# ---------------------------------------------------------------- one conversation

@dataclass
class Turn:
    """One thing AuTutA says (spoken: kn; shown: kn, roman, en)."""
    kn: str
    en: str
    status: str = "reply"     # open | reply | check | confirmed | denied | unclear | not_heard | bye | fallback
    better_kn: str = ""       # how the student could have said it (shown under their line)
    end: bool = False
    tip: str = ""

    def to_json(self) -> dict:
        return {
            "type": "conv", "kn": self.kn, "roman": transliterate(self.kn), "en": self.en, "status": self.status,
            "better_kn": self.better_kn, "better_roman": transliterate(self.better_kn) if self.better_kn else "",
            "end": self.end, "tip": self.tip,
        }


@dataclass
class Conversation:
    scenario: Scenario
    llm: LLM
    checked: Optional[CheckedKannada] = None        # the lessons' checked lines (app.py passes them)
    translate: Optional[Translate] = None           # Sarvam English -> Kannada, when SARVAM_API_KEY is set
    history: list = field(default_factory=list)     # [{"role", "kn", "en"}] the dialogue so far
    pending: Optional[dict] = None                  # the reply to a guess, while AuTutA checks it
    unclear_run: int = 0
    done: bool = False
    last_llm: Optional[dict] = None                 # the LLM's output behind the last turn (for the log)
    prompt_bank: list = field(default_factory=list) # the checked lines numbered in this turn's prompt
    learner_name: Optional[tuple] = None            # (as said, in English letters), once they say it
    llm_kannada: bool = False                       # LELA_CONV_KANNADA=llm: AuTutA says the model's own Kannada

    @property
    def questions(self) -> list[tuple[str, str]]:
        return SCENARIO_QUESTIONS.get(self.scenario.id, [])

    @property
    def bank(self) -> list[tuple[str, str]]:
        lines = self.checked.lines_for(self.scenario.id) if self.checked else []
        return self.questions + [kv for kv in lines if kv not in self.questions]

    def asked(self) -> set:
        return {h["kn"] for h in self.history if h["role"] == "assistant"}

    def asked_questions(self) -> list[tuple[str, str]]:
        """The scenario questions AuTutA has already asked: said word for word, or in other Kannada
        words (a Sarvam translation) whose English is the same question."""
        said_kn = " ".join(self.asked())
        said_en = [h["en"] for h in self.history if h["role"] == "assistant"]
        return [q for q in self.questions
                if q[0] in said_kn or any(same_question(q[1], s) for en in said_en for s in _en_questions(en))]

    def next_question(self) -> Optional[tuple[str, str]]:
        """The scenario's next question AuTutA has not asked yet (said as part of any turn)."""
        done = self.asked_questions()
        return next((q for q in self.questions if q not in done), None)

    def repeated_questions(self, reply_en: str) -> set:
        """Which sentences of reply_en (by position) ask a scenario question AuTutA already asked."""
        done = [q[1] for q in self.asked_questions()]
        return {i for i, s in enumerate(_en_sentences(reply_en))
                if s.endswith("?") and any(same_question(d, s) for d in done)}

    def drop_repeated_question(self, reply_en: str) -> str:
        """reply_en without a scenario question AuTutA already asked (the model sometimes goes back
        to the first topic). What is left gets the next question added later, as for any statement."""
        drop = self.repeated_questions(reply_en)
        keep = [s for i, s in enumerate(_en_sentences(reply_en)) if i not in drop]
        return " ".join(keep).strip() or ("Okay." if drop else reply_en)

    def drop_repeated_question_kn(self, reply_en: str, reply_kn: str) -> str:
        """The model's Kannada without the same sentences, when it has one Kannada sentence per English
        sentence; "" when they don't line up (then Sarvam translates the shortened English)."""
        drop = self.repeated_questions(reply_en)
        en, kn = _en_sentences(reply_en), _en_sentences(reply_kn)
        if not drop or not kn or len(kn) != len(en):
            return "" if drop else reply_kn
        return " ".join(s for i, s in enumerate(kn) if i not in drop).strip()

    def unknown_share(self, text: str) -> float:
        """Share of the words that are not Kannada words LeLa knows (by sound, so ASR spellings
        like ಮಾನೆ for ಮನೆ count as known). 'ಮಲ್ಲಿಕಾ ಮಾನೆ ಸ್ನಾಯತು' is mostly unknown."""
        if self.checked is None or not has_kannada(text):
            return 0.0
        name = set(word_keys(self.learner_name[0])) if self.learner_name else set()
        keys = word_keys(text)
        unknown = [k for k in keys if k not in self.checked.sound_words
                   and not any(k.startswith(w) and len(w) >= 4 and len(k) - len(w) <= 4 for w in self.checked.sound_words | name)]
        if len(unknown) < 2 and len(keys) > 1:
            return 0.0
        return len(unknown) / len(keys) if keys else 0.0

    def doubtful(self, text: str) -> bool:
        return self.unknown_share(text) >= DOUBT_SHARE

    @property
    def phrases(self) -> list[str]:
        return self.checked.phrases if self.checked else []

    def recent(self, n: int = 6) -> set:
        """What AuTutA said lately: not said again."""
        return {h["kn"] for h in self.history[-2 * n:] if h["role"] == "assistant"}

    def pick_bank(self, about: str, k: int = PROMPT_BANK) -> list[tuple[str, str]]:
        """The k checked lines that share the most words with `about` (the last lines of the talk),
        rare words counting more than common ones (ಹಾಲು more than ಇದೆ), lesson order breaking ties;
        lines AuTutA just said come last."""
        bank, recent = self.bank, self.recent()
        freq: dict[str, int] = {}
        for kn, _ in bank:
            for w in set(word_keys(kn)):
                freq[w] = freq.get(w, 0) + 1
        want = set(word_keys(about))

        def score(kn: str) -> float:
            return sum(1.0 / freq.get(w, 1) for w in set(word_keys(kn)) & want)

        scored = sorted(enumerate(bank), key=lambda ix: (ix[1][0] in recent, -score(ix[1][0]), ix[0]))
        return [kv for _, kv in scored[:k]]

    @property
    def system(self) -> str:
        s = self.scenario
        bank = "\n".join(f"{i}. {roman(kn)} = {en}" for i, (kn, en) in enumerate(self.prompt_bank)) or "(none)"
        name_line = f" The learner's name is {self.learner_name[1]}." if self.learner_name else ""
        topics = "; ".join(en.rstrip("?.") for _, en in self.questions) or "the scenario"
        done, nxt = self.asked_questions(), self.next_question()
        progress = ""
        if done:
            progress += " Already asked (never ask these again): " + "; ".join(en.rstrip("?.") for _, en in done) + "."
        if done and nxt:
            progress += f" Next topic: {nxt[1].rstrip('?.')}."
        prompt = SYSTEM_PROMPT.format(name=NAME, setting=s.setting, role=s.role, learner=s.learner, bank=bank,
                                      name_line=name_line, topics=topics, progress=progress)
        if self.llm_kannada:
            prompt = prompt.replace("written in English letters", "in Kannada script and in English letters") + KANNADA_FIELDS
        return prompt

    def opening(self) -> Turn:
        return self._say(Turn(self.scenario.opener_kn, self.scenario.opener_en, status="open"))

    def _say(self, turn: Turn) -> Turn:
        self.history.append({"role": "assistant", "kn": turn.kn, "en": turn.en})
        return turn

    def not_heard(self) -> Turn:
        self.unclear_run += 1
        return Turn(*NOT_HEARD, status="not_heard", tip=TIP_UNCLEAR if self.unclear_run >= 2 else "")

    def messages(self, turns: int = HISTORY_TURNS, bank: int = PROMPT_BANK) -> list[dict]:
        """System prompt (with `bank` checked lines) + the last `turns` lines, all in English letters,
        cut to fit PROMPT_TOKENS: older lines go first, then checked lines (down to 4)."""
        about = " ".join(h["kn"] for h in self.history[-2:])
        while True:
            self.prompt_bank = self.pick_bank(about, bank)
            out = [{"role": "system", "content": self.system}]
            for h in self.history[-turns:]:
                out.append({"role": "assistant", "content": tutor_message(h["kn"], h["en"], self.llm_kannada)}
                           if h["role"] == "assistant"
                           else {"role": "user", "content": user_message(h["kn"], h is self.history[-1] and self.doubtful(h["kn"]),
                                                                          self.llm_kannada)})
            size = sum(estimate_tokens(m["content"]) + 5 for m in out)
            if size <= PROMPT_TOKENS or (turns <= 2 and bank <= 4):
                return out
            if turns > 2:
                turns -= 1
            else:
                bank -= 2

    async def handle(self, text: str, lang: str = "kn") -> Turn:
        text = (text or "").strip()
        self.last_llm = None
        if not text:
            return self.not_heard()
        self.history.append({"role": "user", "kn": text, "en": ""})
        if is_goodbye(text):
            self.done = True
            return self._say(Turn(*BYE, status="bye", end=True))

        prefix = ("", "")
        if self.pending is not None:
            answer = yes_or_no(text)
            pending, self.pending = self.pending, None
            if answer == "yes":
                self.unclear_run = 0
                # The dialogue goes on as if the student had said what AuTutA guessed.
                self.history[-1] = {"role": "user", "kn": pending["meant_kn"], "en": pending["meant_en"]}
                if pending.get("say_kn"):
                    self.last_llm = pending
                    return self._say(Turn(f"{CONFIRMED[0]} {pending['say_kn']}", f"{CONFIRMED[1]} {pending['say_en']}",
                                          status="confirmed"))
                text, prefix = pending["meant_kn"], CONFIRMED   # AuTutA's guess came from the sound alone: ask the model now
            elif answer == "no":
                return self._say(Turn(*DENIED, status="denied"))
            # Anything else: a new try at saying it. Handled below as a new line.

        named = name_from(text)
        if named:
            self.learner_name, self.unclear_run = named, 0
            kn, en = NICE_TO_MEET if named[0] else NICE_TO_MEET_NO_NAME
            q = self.next_question()
            return self._say(Turn(kn.format(name=named[0]) + (f" {q[0]}" if q else ""),
                                  en.format(name=named[1]) + (f" {q[1]}" if q else ""), status="name"))

        reply = await self._ask_llm()
        if reply is None:
            return self._say(self.keep_going())
        fixed = fixed_version(text, self.phrases) if has_kannada(text) else None
        if reply["status"] == "clear" and not prefix[0] and not fixed and self.doubtful(text):
            reply["status"] = "guess"   # mostly unknown words: check before answering, don't invent a topic
        if reply["status"] == "guess":
            # "Did you say <X>?" with a checked sentence that sounds like what they said, else a
            # Sarvam translation of what the model thinks they meant; with neither, "didn't understand".
            guess = fixed or (fixed_version(text, self.phrases, word_min=0.5) if len(text.split()) >= 2 else None)
            if guess is None and self.llm_kannada and reply.get("meant_kn"):
                guess = reply["meant_kn"]
            if guess is None and self.translate and reply["meant_en"]:
                try:
                    guess = shorten(clean_kn(await self.translate(reply["meant_en"]))) or None
                except Exception as e:
                    print(f"[Conv] translate failed: {type(e).__name__}: {e!r}")
            if guess is None:
                reply["status"] = "unclear"
            else:
                reply["meant_kn"] = guess
        if reply["status"] == "unclear":
            self.unclear_run += 1
            return self._say(Turn(*UNCLEAR, status="unclear", tip=TIP_UNCLEAR if self.unclear_run >= 2 else ""))
        self.unclear_run = 0
        if reply["reply_en"]:
            cut = self.drop_repeated_question(reply["reply_en"])
            if cut != reply["reply_en"]:
                if reply.get("reply_kn"):
                    reply["reply_kn"] = self.drop_repeated_question_kn(reply["reply_en"], reply["reply_kn"])
                    if not reply["reply_kn"]:
                        reply["kn_note"] = "it repeated a question already asked, and its sentences don't line up"
                print(f"[Conv] dropped a question already asked: {reply['reply_en']!r} -> {cut!r}")
                reply["reply_en"] = cut

        say = await self._choose_reply(reply)
        if say is None:
            return self._say(self.keep_going())
        reply["say_kn"], reply["say_en"], reply["source"] = say
        if reply["status"] != "guess" and not say[0].rstrip().endswith("?"):
            q = self.next_question()   # keep the scenario going: its next question
            if q and q[0] not in say[0]:
                en_has_q = any(same_question(q[1], s) for s in _en_questions(say[1]))
                say = (f"{say[0]} {q[0]}", say[1] if en_has_q else f"{say[1]} {q[1]}", say[2])
        if prefix[0]:
            say = (f"{prefix[0]} {say[0]}", f"{prefix[1]} {say[1]}", say[2])
        if reply["status"] == "guess":
            self.pending = reply
            meant_en = (reply["meant_en"] or transliterate(reply["meant_kn"])).rstrip(".!?")
            return self._say(Turn(CHECK[0].format(meant=reply["meant_kn"].rstrip(".!?")),
                                  CHECK[1].format(meant_en=meant_en), status="check"))
        return self._say(Turn(say[0], say[1], status="confirmed" if prefix[0] else "reply", better_kn=fixed or ""))

    def keep_going(self) -> Turn:
        """A hand-written "go on" line, never the one AuTutA said last."""
        last = next((h["kn"] for h in reversed(self.history) if h["role"] == "assistant"), "")
        recent = self.recent(3)
        options = [kv for kv in KEEP_GOING if kv[0] not in recent] or [kv for kv in KEEP_GOING if kv[0] != last]
        return Turn(*options[0], status="fallback")

    def closest_line(self, reply_en: str) -> Optional[tuple[str, str]]:
        """The checked lesson line whose English is closest in meaning to what the model wanted to say."""
        want, recent = en_words(reply_en), self.recent()
        best, score = None, 0.0
        for kn, en in self.bank:
            words = en_words(en)
            if kn in recent or not words:
                continue
            sc = len(want & words) / (len(words) ** 0.5)
            if sc > score:
                best, score = (kn, en), sc
        return best

    async def _choose_reply(self, reply: dict) -> Optional[tuple[str, str, str]]:
        """(Kannada, English, where it came from): a Sarvam translation of the model's English reply,
        else the checked line it picked, else the checked line closest in meaning to its English;
        None if none of these (then a hand-written "go on" line). With LELA_CONV_KANNADA=llm the model's
        own Kannada comes first, when it looks like Kannada; otherwise it is never used."""
        if self.llm_kannada and reply.get("reply_kn") and reply["reply_en"]:
            return reply["reply_kn"], reply["reply_en"], "llm"
        if self.llm_kannada:
            why = reply.get("kn_note") or ("missing" if "reply_kn_raw" not in reply else "not Kannada script")
            print(f"[Conv] model's Kannada not used ({why}): {reply.get('reply_kn_raw', '')!r}")
        if self.translate and reply["reply_en"]:
            try:
                kn = shorten(clean_kn(await self.translate(reply["reply_en"])))
                if has_kannada(kn):
                    return kn, reply["reply_en"], "translated"
            except Exception as e:
                print(f"[Conv] translate failed: {e}")
        bank, recent = self.prompt_bank, self.recent()
        if 0 <= reply["pick"] < len(bank) and bank[reply["pick"]][0] not in recent:
            kn, en = bank[reply["pick"]]
            return kn, en, "bank"
        near = self.closest_line(reply["reply_en"])
        if near:
            return near[0], near[1], "closest"
        return None

    async def _ask_llm(self) -> Optional[dict]:
        """The model's reply, parsed. An HTTP error or a broken answer ("!!!!!!", random words) is
        tried once more with a short prompt and no sampling."""
        reply = None
        for turns, bank, temp in ((HISTORY_TURNS, PROMPT_BANK, 0.3), (2, 6, 0.0)):
            try:
                raw = await self.llm(self.messages(turns, bank), temp)
            except Exception as e:   # LLM down or slow: a hand-written line, the talk goes on
                print(f"[Conv] LLM failed ({turns} lines of history, {bank} checked lines): {type(e).__name__}: {e!r}")
                continue
            reply = parse_reply(raw) if not degenerate(raw) else None
            if reply is not None:
                break
            print(f"[Conv] unusable LLM reply ({turns} lines of history, {bank} checked lines, "
                  f"{len(raw or '')} chars): {raw[:400]!r}")
        self.last_llm = reply
        return reply


# ---------------------------------------------------------------- logging (LOG_CONVERSATION=1)

def log_enabled() -> bool:
    return (os.getenv("LOG_CONVERSATION") or os.getenv("LELA_LOG_CONVERSATION") or "0") == "1"


def _now() -> datetime:
    return datetime.now(timezone.utc)


def audio_ext(data: bytes) -> str:
    """File type of a browser recording: Chrome / Firefox send webm, Safari mp4."""
    if data[:4] == b"\x1a\x45\xdf\xa3":
        return "webm"
    if data[4:8] == b"ftyp":
        return "m4a"
    if data[:4] == b"OggS":
        return "ogg"
    return "wav" if data[:4] == b"RIFF" else "bin"


class ConversationLog:
    """Every turn of one conversation, with the student's audio; see the module docstring for the layout."""

    def __init__(self, root: str, user_key: str, user: str, scenario: Scenario, system: str, enabled: bool):
        self.enabled = enabled and bool(user_key)
        self.root = root
        self.id = _now().strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:6]
        self.rel_dir = os.path.join(user_key or "_", _now().strftime("%Y-%m-%d"))
        self.dir = os.path.join(root, self.rel_dir)
        self.path = os.path.join(self.dir, f"{self.id}.jsonl")
        self.audio_dir = os.path.join(self.dir, self.id)
        self.user, self.scenario, self.system = user, scenario, system
        self.started = _now().isoformat(timespec="seconds")
        self.messages: list[dict] = []
        self.n = 0
        self.lock = threading.Lock()
        self.closed = False

    def _append(self, path: str, obj: dict) -> None:
        if not self.enabled:
            return
        try:
            with self.lock:
                os.makedirs(os.path.dirname(path), exist_ok=True)
                with open(path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(obj, ensure_ascii=False) + "\n")
        except OSError as e:
            print(f"[Conv] could not write {path}: {e}")

    def _event(self, obj: dict) -> None:
        self._append(self.path, {"t": _now().isoformat(timespec="seconds"), **obj})

    def start(self) -> None:
        self._event({"event": "start", "id": self.id, "user": self.user, "scenario": self.scenario.id,
                     "scenario_label": self.scenario.label, "system": self.system})

    def audio(self, data: bytes, lang: str) -> str:
        """Save one recording; returns its path relative to the log root (conversation_logs/), or ""."""
        if not self.enabled or not data:
            return ""
        self.n += 1
        name = f"{self.n:03d}_{lang}.{audio_ext(data)}"   # saved as the browser sent it
        try:
            os.makedirs(self.audio_dir, exist_ok=True)
            with open(os.path.join(self.audio_dir, name), "wb") as f:
                f.write(data)
            return os.path.join(self.rel_dir, self.id, name)
        except OSError as e:
            print(f"[Conv] could not save audio: {e}")
            return ""

    def tutor(self, turn: Turn, llm: Optional[dict] = None) -> None:
        msg = {"role": "assistant", "content": turn.kn, "en": turn.en, "status": turn.status}
        if turn.better_kn:
            msg["better_kn"] = turn.better_kn
        self.messages.append(msg)
        self._event({"event": "turn", "who": "tutor", **msg, **({"llm": llm} if llm else {})})

    def student(self, text: str, lang: str, typed: bool, audio: str, asr_secs: Optional[float] = None) -> None:
        msg = {"role": "user", "content": text or "", "lang": lang, "typed": typed, "audio": audio}
        self.messages.append(msg)
        self._event({"event": "turn", "who": "student", **msg,
                     **({"asr_secs": round(asr_secs, 2)} if asr_secs is not None else {})})

    def end(self, reason: str) -> None:
        if self.closed:
            return
        self.closed = True
        self._event({"event": "end", "reason": reason, "turns": len(self.messages)})
        if len(self.messages) > 1:   # something was said back: worth keeping for training
            self._append(os.path.join(self.root, "dataset.jsonl"), {
                "id": self.id, "user": self.user, "scenario": self.scenario.id,
                "scenario_label": self.scenario.label, "started": self.started,
                "ended": _now().isoformat(timespec="seconds"), "end_reason": reason,
                "system": self.system, "messages": self.messages,
            })


# ---------------------------------------------------------------- server wiring (called by app.py)

def register(app, *, transcribe, synthesize, http, llm_url: str, llm_model: str, user_key, base_dir: str,
             tts_error=lambda: None, log_partial: bool = False, translate: Optional[Translate] = None,
             lesson_dir: Optional[str] = None) -> None:
    """Add /conversation, /api/scenarios and /ws/conversation to the FastAPI app.
    transcribe(bytes, lang, partial) and synthesize(kn) are app.py's blocking model calls; http() its httpx client."""
    from fastapi import WebSocket, WebSocketDisconnect
    from fastapi.responses import FileResponse

    log_root = os.getenv("LELA_CONV_LOG_DIR", os.path.join(base_dir, "conversation_logs"))
    checked = default_checked(lesson_dir or os.getenv("LELA_LESSONS_DIR", os.path.join(base_dir, "lessons")))
    llm_kannada = CONV_KANNADA == "llm"
    if llm_kannada:
        says = "the LLM's own Kannada (LELA_CONV_KANNADA=llm)" + (", Sarvam when it looks broken" if translate else "")
    else:
        says = 'a Sarvam translation of the LLM reply' if translate else 'the checked line the LLM picks (set SARVAM_API_KEY for freer replies)'
    print(f"[Init] Conversation mode: {sum(len(v) for v in checked.bank.values())} checked lesson lines; AuTutA says {says}")
    print(f"[Init] Conversation mode version {VERSION} ({os.path.abspath(__file__)})")
    print(f"[Init] Conversation mode at /conversation; logging {'ON -> ' + log_root if log_enabled() else 'off (LOG_CONVERSATION=1 to save)'}")

    async def llm(messages: list, temperature: float = 0.3) -> str:
        payload = {"model": llm_model, "messages": messages, "temperature": temperature,
                   "max_tokens": MAX_TOKENS_KN if llm_kannada else MAX_TOKENS,
                   "response_format": {"type": "json_schema", "json_schema": {
                       "name": "autuTa_turn", "schema": RESPONSE_SCHEMA_KN if llm_kannada else RESPONSE_SCHEMA}}}
        resp = await http().post(llm_url, json=payload, timeout=LLM_TIMEOUT)
        if resp.status_code >= 400:   # vLLM says why (e.g. "maximum context length is 3072 tokens")
            raise RuntimeError(f"HTTP {resp.status_code}: {resp.text[:300]}")
        return resp.json()["choices"][0]["message"]["content"]

    @app.get("/conversation")
    async def conversation_page():
        return FileResponse(os.path.join(base_dir, "conversation.html"), headers={"Cache-Control": "no-cache"})

    @app.get("/api/scenarios")
    async def api_scenarios():
        return {"scenarios": [{"id": s.id, "label": s.label} for s in SCENARIOS]}

    @app.websocket("/ws/conversation")
    async def ws_conversation(ws: WebSocket):
        # /ws/conversation?user=<name>&scenario=<id>
        await ws.accept()
        user = ws.query_params.get("user", "").strip()[:60]
        if not user_key(user):
            await ws.close(code=4400, reason="Enter your name first")
            return
        scenario = SCENARIOS_BY_ID.get(ws.query_params.get("scenario", ""))
        if scenario is None:
            await ws.close(code=4404, reason="Pick a scenario")
            return
        conv = Conversation(scenario, llm, checked=checked, translate=translate, llm_kannada=llm_kannada)
        log = ConversationLog(log_root, user_key(user), user, scenario, conv.system, enabled=log_enabled())
        log.start()
        print(f"[Conv] {user}: {scenario.label}")
        lock = asyncio.Lock()   # one reply at a time

        async def say(turn: Turn, llm_out: Optional[dict] = None) -> None:
            how = turn.status + (f", {llm_out['source']}" if llm_out and llm_out.get("source") else "")
            print(f"[Conv] AuTutA ({how}): {transliterate(turn.kn)} | {turn.en}"
                  + (f" | better: {transliterate(turn.better_kn)}" if turn.better_kn else ""))
            log.tutor(turn, llm_out)
            await ws.send_text(json.dumps(turn.to_json(), ensure_ascii=False))
            audio = await asyncio.to_thread(synthesize, turn.kn)
            if audio:
                await ws.send_bytes(audio)
            await ws.send_text(json.dumps({"type": "turn_end", "tts_error": None if audio else tts_error()}))

        next_partial, partial_lang = False, "kn"
        reason = "closed"
        try:
            await say(conv.opening())
            while not conv.done:
                msg = await ws.receive()
                if msg["type"] == "websocket.disconnect":
                    break
                if msg.get("text") is not None:
                    data = json.loads(msg["text"])
                    if data.get("type") == "partial_audio":
                        next_partial, partial_lang = True, ("en" if data.get("lang") == "en" else "kn")
                        continue
                    if data.get("type") == "end":           # the page's "End conversation"
                        async with lock:
                            conv.done = True
                            reason = "ended_by_button"
                            await say(Turn(*BYE, status="bye", end=True))
                        break
                    if data.get("type") != "text" or not str(data.get("text", "")).strip():
                        continue
                    text = str(data["text"]).strip()[:500]
                    lang = "kn" if has_kannada(text) else "en"
                    log.student(text, lang, True, "")
                    await ws.send_text(json.dumps({"type": "heard", "text": text,
                                                   "roman": transliterate(text) if lang == "kn" else text},
                                                  ensure_ascii=False))
                elif next_partial:
                    next_partial = False
                    t0 = time.perf_counter()
                    text = await asyncio.to_thread(transcribe, msg["bytes"], partial_lang, True)
                    if log_partial:
                        print(f"[Conv:partial] {time.perf_counter() - t0:.2f}s: '{text}'")
                    await ws.send_text(json.dumps({"type": "partial", "roman": transliterate(text) if text else ""},
                                                  ensure_ascii=False))
                    continue
                else:
                    lang = "kn"
                    audio_path = await asyncio.to_thread(log.audio, msg["bytes"], lang)
                    t0 = time.perf_counter()
                    text = await asyncio.to_thread(transcribe, msg["bytes"], lang) or ""
                    secs = time.perf_counter() - t0
                    print(f"[Conv:ASR] {secs:.2f}s '{text}'")
                    log.student(text, lang, False, audio_path, secs)
                    await ws.send_text(json.dumps({"type": "heard", "text": text, "roman": transliterate(text)},
                                                  ensure_ascii=False))
                async with lock:
                    turn = await conv.handle(text, lang)
                    await say(turn, conv.last_llm)   # the LLM's own output is logged with the turn it made
                    if turn.end:
                        reason = "goodbye"
        except WebSocketDisconnect:
            pass
        except Exception as e:
            print(f"[Conv] error: {e}")
        finally:
            log.end(reason)
            print(f"[Conv] {user}: {scenario.label} ended ({reason})")
            try:
                await ws.close()
            except Exception:
                pass
