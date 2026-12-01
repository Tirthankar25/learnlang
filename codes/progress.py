"""Lessons on disk and each learner's progress card per lesson.

Pure Python (no torch / FastAPI) so it can be unit-tested without a GPU.

Lessons:  lessons/<track>_<NN>_<topic>.json, e.g. lessons/basics_01_greetings.json or
          lessons/family_08_morning_at_home.json, plus lessons/placement.json. The track (flow.TRACKS)
          must match the file's "track"; NN sets the order inside the track and gives the lesson its
          code ("F8") and label ("Family 8"). Add a lesson by dropping in the next file and restarting.
          Other .json files (such as the old lessonN.json names) are ignored with a warning.
          Each lesson's steps are expanded into AuTut's four-part flow when loaded (flow.py):
          concept intro, guided repetition, micro-roleplay, mastery check, wrap-up.
Progress: progress/<user>.json, one file per learner, holding one card per lesson id:
  {
    "status": "not_started" | "in_progress" | "completed",
    "step": 2,                 # where to resume (index into the lesson's steps)
    "total": 5,                # steps in the lesson
    "results": {"greet": "first_try", "how_are_you": "passed"},   # this run, see LessonSession.results
    "first_try": 1,            # steps passed first time in this run
    "best_first_try": 4,       # best over finished runs
    "completions": 1,          # how many times the lesson was finished
    "mastery": {"right": 2, "total": 3},   # mastery check of this run (first-try passes)
    "best_mastery": 3,         # best mastery check over finished runs
    "flow": 2,                 # flow.FLOW_VERSION the card was saved under
    "started_at": "...", "last_played": "...", "completed_at": "..."
  }
Lesson schema v2 (all optional, old files keep working): "track" (flow.TRACKS: basics, classroom,
family, ...), "level" (1 survival phrases, 2 guided exchanges with a phrase bank, 3 free role-play),
"requires" (lesson ids or track names the Planner wants done first), "register" ("colloquial",
"formal" or "both"), "functions" (what the learner can do afterwards, in English), "reviewed"
(false: drafted without a native speaker's check; shown as "Draft"). A step may carry "variants"
(the phrase bank, see flow.pick_variants). lessons/placement.json is the optional placement check.
Lessons are listed in course order (planner.course_key): track, then level, then file number.

A card may also hold "review_items" (the earlier steps reviewed in this run, see planner.py) and
"errors" (the Assessor's tags for this run, see LessonSession.errors). The learner file also keeps
"placement" (the placement check's result), "reviews" (spaced-review boxes per "lesson:step") and
"error_counts" (tags over all finished runs).

Learners identify themselves by name only (no password): fine for a family or classroom machine,
not for anything exposed to the internet.
"""

from __future__ import annotations

import json
import os
import re
import threading
from datetime import datetime, timezone

from flow import FLOW_VERSION, TRACK_CODES, TRACK_LABELS, TRACK_SHORT, TRACKS, build_flow, track_of
from planner import course_key, next_unit, placement_result, update_review
from translit import roman_view

_LESSON_FILE = re.compile(r"^([a-z]+)_(\d{1,3})_[a-z0-9_]+\.json$")
PLACEMENT_FILE = "placement.json"
_UNSAFE = re.compile(r"[^\w-]+", re.UNICODE)


def load_lessons(lesson_dir: str) -> list[dict]:
    """Every <track>_<NN>_<topic>.json in lesson_dir (and placement.json), in course order:
    track (flow.TRACKS), then level, then NN. Adds "num" (short code, "F8") and "label" ("Family 8")."""
    found = []
    for name in sorted(os.listdir(lesson_dir)):
        if not name.endswith(".json"):
            continue
        m = _LESSON_FILE.match(name)
        if name == PLACEMENT_FILE:
            track, n = "placement", 0
        elif m and m.group(1) in TRACKS:
            track, n = m.group(1), int(m.group(2))
        else:
            print(f"[Lessons] ignored {name}: lesson files are named <track>_<NN>_<topic>.json "
                  f"(track one of {', '.join(TRACKS[1:])}), or placement.json")
            continue
        with open(os.path.join(lesson_dir, name), encoding="utf-8") as f:
            lesson = json.load(f)
        if lesson.get("track", track) != track:
            raise ValueError(f"{name}: the file name says track {track!r}, the file says {lesson.get('track')!r}")
        lesson["track"] = track
        lesson["file"] = name
        lesson["num"] = TRACK_CODES[track] + (str(n) if n else "")
        lesson["label"] = TRACK_SHORT[track] + (f" {n}" if n else "")
        lesson["steps"] = build_flow(lesson)
        found.append(((TRACKS.index(track), n), lesson))
    found = [l for _, l in sorted(found, key=lambda t: t[0])]
    found = [l for _, l in sorted(enumerate(found), key=lambda t: course_key(t[1], t[0]))]
    nums = [l["num"] for l in found]
    if len(nums) != len(set(nums)):
        raise ValueError(f"Two lesson files in {lesson_dir} share a track and number: {nums}")
    ids = [l["id"] for l in found]
    if len(ids) != len(set(ids)):
        raise ValueError(f"Two lesson files in {lesson_dir} share an id: {ids}")
    if not found:
        raise FileNotFoundError(f"No lesson files (<track>_<NN>_<topic>.json) in {lesson_dir}")
    return found


def lesson_summary(lesson: dict) -> dict:
    """What the lesson picker shows."""
    phases = []
    for st in lesson["steps"]:
        if st.get("phase") and st["phase"] not in phases:
            phases.append(st["phase"])
    title, summary = lesson.get("title", lesson["id"]), lesson.get("summary_en", "")
    tr = track_of(lesson)
    return {"id": lesson["id"], "num": lesson["num"], "label": lesson.get("label", lesson["num"]),
            "file": lesson.get("file", ""), "title": title,
            "summary": summary, "steps": len(lesson["steps"]), "phases": phases,
            "step_phases": [st.get("phase", "roleplay") for st in lesson["steps"]],
            # English letters only, for learners who read no Kannada script.
            "title_roman": roman_view(title), "summary_roman": roman_view(summary),
            "track": tr, "track_label": TRACK_LABELS.get(tr, tr), "level": int(lesson.get("level") or 1),
            "reviewed": lesson.get("reviewed", True) is not False}


def user_key(name: str) -> str:
    """Display name -> file-safe key. 'Tirthankar B.' -> 'tirthankar_b'. Kannada letters are kept."""
    key = _UNSAFE.sub("_", (name or "").strip().lower()).strip("_")
    return key[:40]


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def empty_card(lesson: dict) -> dict:
    return {"status": "not_started", "step": 0, "total": len(lesson["steps"]), "results": {},
            "first_try": 0, "best_first_try": 0, "completions": 0,
            "mastery": None, "best_mastery": 0, "flow": FLOW_VERSION,
            "started_at": None, "last_played": None, "completed_at": None,
            "review_items": [], "errors": []}


class ProgressStore:
    """Reads and writes progress/<user>.json. One lock for all users: writes are tiny and rare."""

    def __init__(self, root: str, lessons: list[dict]):
        self.root = root
        self.lessons = {l["id"]: l for l in lessons}
        self.order = [l["id"] for l in lessons]
        self.lock = threading.Lock()
        os.makedirs(root, exist_ok=True)

    def _path(self, key: str) -> str:
        return os.path.join(self.root, f"{key}.json")

    def _read(self, key: str) -> dict:
        try:
            with open(self._path(key), encoding="utf-8") as f:
                return json.load(f)
        except FileNotFoundError:
            return {"lessons": {}}
        except (OSError, ValueError) as e:  # a damaged file must not lock the learner out
            print(f"[Progress] could not read {self._path(key)}: {e}; starting fresh")
            return {"lessons": {}}

    def _write(self, key: str, data: dict) -> None:
        os.makedirs(self.root, exist_ok=True)  # in case the folder was removed while running
        tmp = self._path(key) + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=1)
        os.replace(tmp, self._path(key))  # atomic: a crash never leaves half a file

    def cards(self, name: str) -> dict:
        """{lesson_id: card} for every lesson, in lesson order (not-started lessons included)."""
        key = user_key(name)
        with self.lock:
            saved = self._read(key)["lessons"] if key else {}
        out = {}
        for lid in self.order:
            card = empty_card(self.lessons[lid])
            card.update(saved.get(lid, {}))
            if lid in saved and "flow" not in saved[lid]:
                card["flow"] = None  # saved before the four-part flow
            # The lesson file may have changed; a run with review steps is that much longer.
            card["total"] = len(self.lessons[lid]["steps"]) + len(card.get("review_items") or [])
            card["step"] = min(card["step"], card["total"] - 1)
            out[lid] = card
        return out

    def learner(self, name: str) -> dict:
        """The learner-wide record: {"placement", "reviews", "error_counts"} (see module docstring)."""
        key = user_key(name)
        if not key:
            return {"placement": None, "reviews": {}, "error_counts": {}}
        with self.lock:
            data = self._read(key)
        return {"placement": data.get("placement"), "reviews": data.get("reviews") or {},
                "error_counts": data.get("error_counts") or {}}

    def next_lesson(self, name: str) -> str:
        """The lesson to suggest (planner.next_unit): the one in progress, else the next not started."""
        return next_unit([self.lessons[i] for i in self.order], self.cards(name), self.learner(name))

    def set_review_items(self, name: str, lesson_id: str, keys: list[str]) -> dict:
        """Save which earlier steps ("lesson:step") this run reviews, so a resumed run asks the same."""
        card = self.cards(name)[lesson_id]
        card["review_items"] = list(keys)
        card["total"] = len(self.lessons[lesson_id]["steps"]) + len(keys)
        self._save(name, lesson_id, card)
        return card

    def start(self, name: str, lesson_id: str, restart: bool = False) -> dict:
        """Card for a session that is starting. Resumes an unfinished run; a finished lesson
        (or restart=True) starts a new run at step 0, keeping completions and the best score."""
        card = self.cards(name)[lesson_id]
        # A run saved before the four-part flow has step numbers that no longer line up: start over.
        if restart or card["status"] != "in_progress" or card.get("flow") != FLOW_VERSION:
            card.update(step=0, results={}, first_try=0, mastery=None, started_at=_now(),
                        review_items=[], errors=[])
            card["total"] = len(self.lessons[lesson_id]["steps"])
        card["flow"] = FLOW_VERSION
        card["status"] = "in_progress"  # a replay of a finished lesson keeps its completions count
        card["last_played"] = _now()
        self._save(name, lesson_id, card)
        return card

    def update(self, name: str, lesson_id: str, session) -> dict:
        """Card after a turn of a LessonSession (tutor.py)."""
        card = self.cards(name)[lesson_id]
        before = dict(card.get("results") or {})
        card["results"] = dict(session.results)
        card["errors"] = list(getattr(session, "errors", []) or [])
        card["total"] = len(session.lesson["steps"])
        learner_changes = {}
        new_reviews = {sid: r for sid, r in session.results.items()
                       if sid.startswith("review__") and sid not in before}
        if new_reviews:
            reviews = self.learner(name)["reviews"]
            for sid, r in new_reviews.items():
                st = next((x for x in session.lesson["steps"] if x["id"] == sid), None)
                if st and st.get("review_of"):
                    update_review(reviews, st["review_of"], r)
            learner_changes["reviews"] = reviews
        card["first_try"] = sum(1 for r in session.results.values() if r == "first_try")
        card["mastery"] = session.mastery_score()
        card["last_played"] = _now()
        if session.done:
            card["step"] = card["total"] - 1
            if card["status"] != "completed":  # count each finished run once
                card["status"] = "completed"
                card["completions"] += 1
                card["completed_at"] = card["last_played"]
                card["best_first_try"] = max(card["best_first_try"], card["first_try"])
                if card["mastery"]:
                    card["best_mastery"] = max(card.get("best_mastery") or 0, card["mastery"]["right"])
                counts = self.learner(name)["error_counts"]
                for e in card["errors"]:
                    counts[e["tag"]] = counts.get(e["tag"], 0) + 1
                learner_changes["error_counts"] = counts
                if track_of(self.lessons[lesson_id]) == "placement":
                    learner_changes["placement"] = dict(placement_result(session.lesson, session.results),
                                                        at=card["completed_at"])
        else:
            card["step"] = session.step_idx
        self._save(name, lesson_id, card, learner_changes)
        return card

    def reset(self, name: str, lesson_id: str) -> dict:
        """Wipe one lesson for this learner: back to step 0 with no scores, completions or bests,
        as if never played. Other lessons are untouched."""
        card = empty_card(self.lessons[lesson_id])
        extra = {"placement": None} if track_of(self.lessons[lesson_id]) == "placement" else None
        self._save(name, lesson_id, card, extra)
        return card

    def reset_all(self, name: str) -> dict:
        """Wipe every lesson for this learner (all scores, completions and bests), as if new.
        Returns the fresh cards, as cards() does."""
        key = user_key(name)
        if key:
            with self.lock:
                data = self._read(key)
                data["name"] = name.strip()
                data["lessons"] = {}
                for k in ("placement", "reviews", "error_counts"):
                    data.pop(k, None)
                self._write(key, data)
        return self.cards(name)

    def _save(self, name: str, lesson_id: str, card: dict, learner: dict | None = None) -> None:
        key = user_key(name)
        if not key:
            return
        with self.lock:
            data = self._read(key)
            data["name"] = name.strip()
            data.setdefault("lessons", {})[lesson_id] = card
            for k, v in (learner or {}).items():
                data[k] = v
            self._write(key, data)
