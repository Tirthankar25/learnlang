"""Session logging: every answer the learner gives and every reply AuTut makes, for later training.

Pure Python (no torch / FastAPI). Layout under LELA_LOG_DIR (default ./session_logs):

  session_logs/<learner key>/<YYYY-MM-DD>/<session id>.jsonl    one JSON object per line (events)
  session_logs/<learner key>/<YYYY-MM-DD>/<session id>/<n>_<lang>.wav   the learner's recorded answers

Events: {"t": ISO time, "event": "start" | "turn" | "end", ...}. A "turn" holds the learner's
words ("student": ASR text or typed text, "lang", "typed", "audio": wav file name), where they were
("lesson", "step", "phase"), AuTut's reply ("tutor_kn", "tutor_en", "action", "passed", "score")
and the Assessor's error tags added by that turn ("errors"). Set LELA_LOG_SESSIONS=0 to turn it off.
Logging never breaks a lesson: any write error is printed and ignored.
"""

from __future__ import annotations

import json
import os
import threading
import uuid
from datetime import datetime, timezone


def _now() -> datetime:
    return datetime.now(timezone.utc)


class SessionLog:
    def __init__(self, root: str, user_key: str, lesson_id: str, enabled: bool = True):
        self.enabled = enabled and bool(user_key)
        self.lesson_id = lesson_id
        self.id = _now().strftime("%H%M%S") + "_" + uuid.uuid4().hex[:6]
        self.dir = os.path.join(root, user_key or "_", _now().strftime("%Y-%m-%d"))
        self.path = os.path.join(self.dir, f"{self.id}.jsonl")
        self.audio_dir = os.path.join(self.dir, self.id)
        self.n = 0
        self.lock = threading.Lock()

    def _write(self, obj: dict) -> None:
        if not self.enabled:
            return
        try:
            with self.lock:
                os.makedirs(self.dir, exist_ok=True)
                with open(self.path, "a", encoding="utf-8") as f:
                    f.write(json.dumps({"t": _now().isoformat(timespec="seconds"), **obj}, ensure_ascii=False) + "\n")
        except OSError as e:
            print(f"[Log] could not write {self.path}: {e}")

    def start(self, **info) -> None:
        self._write({"event": "start", "lesson": self.lesson_id, **info})

    def audio(self, data: bytes, lang: str) -> str:
        """Save one recorded answer; returns its file name (relative to the log file), or ""."""
        if not self.enabled or not data:
            return ""
        self.n += 1
        name = f"{self.n:03d}_{lang}.wav"
        try:
            os.makedirs(self.audio_dir, exist_ok=True)
            with open(os.path.join(self.audio_dir, name), "wb") as f:
                f.write(data)
            return f"{self.id}/{name}"
        except OSError as e:
            print(f"[Log] could not save audio: {e}")
            return ""

    def turn(self, *, student: str, lang: str, typed: bool, audio: str, step: dict, turn_json: dict,
             errors: list) -> None:
        self._write({
            "event": "turn", "lesson": self.lesson_id, "step": step.get("id"), "phase": step.get("phase"),
            "variant": step.get("variant"), "student": student, "lang": lang, "typed": typed, "audio": audio,
            "tutor_kn": turn_json.get("teacher_kannada"), "tutor_en": turn_json.get("english_help"),
            "action": turn_json.get("action"), "passed": turn_json.get("passed"), "score": turn_json.get("score"),
            "errors": errors,
        })

    def end(self, **info) -> None:
        self._write({"event": "end", "lesson": self.lesson_id, **info})
