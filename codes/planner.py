"""The Planner: which lesson to suggest next, and which earlier steps to review (spaced repetition).

Pure Python (no torch / FastAPI), rules only: no LLM call, so it is fast, predictable and testable.

Next lesson (next_unit):
  1. a lesson in progress (the one played most recently);
  2. else the first lesson not started, in course order (placement, basics, then the scenarios
     in flow.TRACKS order, level 1 before level 2), whose "requires" are all met;
  3. else the first lesson not started at all; else the first lesson.
  The placement check itself is never suggested (the learner picks it), and when it was passed
  the basics are skipped and count as met for "requires".

Spaced review (review_items): up to REVIEW_MAX roleplay steps from lessons already finished,
asked again near the end of the next lesson. A step is due when the learner needed help with it
("shown" first, then "passed" after coaching) and has not been reviewed yet, or when its review
date has come. Each review moves the step through Leitner boxes: right first time -> next box
(longer wait), else back to box 1. Waits per box: REVIEW_DAYS.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Optional

from flow import TRACKS, phase_of, track_of

REVIEW_MAX = 2
REVIEW_DAYS = (1, 2, 4, 8, 16, 32)
PLACEMENT_PASS = 0.8     # share of placement prompts right first time to skip the basics
_SKIP_IDS = ("intro", "goodbye")


def course_key(lesson: dict, file_order: int) -> tuple:
    """Sort key: track order, then level, then the lesson file order (1, 1a, 1b, 2, ...)."""
    tr = track_of(lesson)
    return (TRACKS.index(tr) if tr in TRACKS else len(TRACKS), int(lesson.get("level") or 1), file_order)


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _parse(ts: Optional[str]) -> Optional[datetime]:
    try:
        return datetime.fromisoformat(ts) if ts else None
    except ValueError:
        return None


def placed_out(learner: dict) -> bool:
    return bool((learner.get("placement") or {}).get("skip_basics"))


def lesson_done(card: dict) -> bool:
    return bool(card.get("completions")) or card.get("status") == "completed"


def requirement_met(req: str, lessons_by_id: dict, cards: dict, learner: dict) -> bool:
    """A "requires" entry is a lesson id or a track name ("basics": every basics lesson done)."""
    if req in lessons_by_id:
        return lesson_done(cards.get(req, {})) or (placed_out(learner) and track_of(lessons_by_id[req]) == "basics")
    if req in TRACKS:
        if req == "basics" and placed_out(learner):
            return True
        ids = [lid for lid, l in lessons_by_id.items() if track_of(l) == req]
        return all(lesson_done(cards.get(lid, {})) for lid in ids)
    return True   # unknown names never lock a lesson


def next_unit(lessons: list[dict], cards: dict, learner: dict) -> str:
    """The lesson id to suggest (see module docstring). lessons: in course order."""
    by_id = {l["id"]: l for l in lessons}
    playable = [l for l in lessons if track_of(l) != "placement"]
    going = [l for l in playable if cards.get(l["id"], {}).get("status") == "in_progress"]
    if going:
        return max(going, key=lambda l: cards[l["id"]].get("last_played") or "")["id"]
    fresh = [l for l in playable if cards.get(l["id"], {}).get("status", "not_started") == "not_started"
             and not lesson_done(cards.get(l["id"], {}))
             and not (placed_out(learner) and track_of(l) == "basics")]
    for l in fresh:
        if all(requirement_met(r, by_id, cards, learner) for r in l.get("requires", [])):
            return l["id"]
    if fresh:
        return fresh[0]["id"]
    return (playable or lessons)[0]["id"]


def _source_step(lesson: dict, step_id: str) -> Optional[dict]:
    """The roleplay step a result key belongs to ("check_x" -> "x"), or None for intro/repeat/etc."""
    sid = step_id.removeprefix("check_")
    if sid in _SKIP_IDS or sid.startswith("rep_") or sid.startswith("review__"):
        return None
    for st in lesson["steps"]:
        if st["id"] == sid and phase_of(st) == "roleplay" and st.get("expected_kn") and st.get("match") != "llm":
            return st
    return None


def review_items(lessons: list[dict], cards: dict, learner: dict, exclude: str = "",
                 now: Optional[datetime] = None, k: int = REVIEW_MAX) -> list[tuple[str, dict]]:
    """[(lesson id, roleplay step)] to review in the next run, most needed first (module docstring)."""
    now = now or _now()
    reviews = learner.get("reviews") or {}
    ranked = []
    for order, l in enumerate(lessons):
        lid = l["id"]
        card = cards.get(lid, {})
        if lid == exclude or track_of(l) == "placement" or not lesson_done(card):
            continue
        seen = set()
        for rid, result in (card.get("results") or {}).items():
            st = _source_step(l, rid)
            if not st or st["id"] in seen:
                continue
            seen.add(st["id"])
            key = f"{lid}:{st['id']}"
            rec = reviews.get(key)
            if rec:
                due = _parse(rec.get("due"))
                if due and due > now:
                    continue
                need = 1   # reviewed before and due again
            elif result == "shown":
                need = 3
            elif result == "passed":
                need = 2
            else:
                continue   # right first time and never reviewed: no need yet
            ranked.append((-need, card.get("completed_at") or "", order, lid, st))
    ranked.sort(key=lambda t: t[:3])
    return [(lid, st) for *_, lid, st in ranked[:k]]


def update_review(reviews: dict, key: str, result: str, now: Optional[datetime] = None) -> dict:
    """After a review step: move it to the next Leitner box (right first time) or back to box 1."""
    now = now or _now()
    box = int((reviews.get(key) or {}).get("box", 0))
    box = min(box + 1, len(REVIEW_DAYS)) if result == "first_try" else 1
    reviews[key] = {"box": box, "last": now.isoformat(timespec="seconds"), "last_result": result,
                    "due": (now + timedelta(days=REVIEW_DAYS[box - 1])).isoformat(timespec="seconds")}
    return reviews[key]


def placement_result(lesson: dict, results: dict) -> dict:
    """{"right", "total", "skip_basics"} from a finished placement check (right = first try)."""
    ids = [st["id"] for st in lesson["steps"] if phase_of(st) not in ("concept", "close")]
    right = sum(1 for i in ids if results.get(i) == "first_try")
    total = len(ids)
    return {"right": right, "total": total, "skip_basics": bool(total) and right >= PLACEMENT_PASS * total}
